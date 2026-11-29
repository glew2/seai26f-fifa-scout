-- step7.lua : "Show me the best trade-offs between how good a player is and
-- how young he is"
-- The answer is a Pareto front: players for whom no other player is both
-- at least as good (OVR+) AND at least as young (Age-), and strictly
-- better on one of the two.
-- Plan:
--   1. Only the free columns cost nothing, so start with 25 diverse players
--      (k-means++ seeding over standardized free columns) to learn how the
--      free stats relate to OVR+ and Age-.
--   2. Fit ridge models for both goals, with lambda tuned by leave-one-out.
--   3. Spend the other 25 labels in rounds of 5. Each round: predict both
--      goals for every unlabelled player, sort the predictions into Pareto
--      layers, and buy the players on the best predicted layers. Within a
--      layer, picks are spread across the age range. Then refit.
--   4. Report the TRUE Pareto front among the labelled players. Those goals
--      were bought from the oracle, so the list is verified, not guessed.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local BUDGET  = 50
local DIVERSE = 25
local ROUND   = 5

ezr.srand(ezr.the.seed)

-- 1. load ------------------------------------------------------------------
local names, pool = nil, {}
for r in ezr.csv(FILE) do
  if not names then names = r else pool[#pool+1] = r end end
local N = #pool

local XN, XJ = {}, {}
for j, s in ipairs(names) do
  if not s:find"[+-]$" then XN[#XN+1], XJ[#XJ+1] = s, j end end
local D = #XN

local mean = {}
for d = 1, D do
  local s, n = 0, 0
  for _, r in ipairs(pool) do
    local v = r[XJ[d]]
    if type(v) == "number" then s, n = s + v, n + 1 end end
  mean[d] = n > 0 and s / n or 0 end

local V = {}
for i, r in ipairs(pool) do
  local x = {}
  for d = 1, D do
    local v = r[XJ[d]]
    x[d] = type(v) == "number" and v or mean[d] end
  V[i] = x end

local sdv = {}
for d = 1, D do
  local v = 0
  for i = 1, N do v = v + (V[i][d] - mean[d])^2 end
  sdv[d] = math.sqrt(v / (N - 1)) + 1e-9 end
local Z = {}
for i = 1, N do
  local z = {}
  for d = 1, D do z[d] = (V[i][d] - mean[d]) / sdv[d] end
  Z[i] = z end

local function dist2(a, b)
  local s = 0
  for d = 1, D do s = s + (a[d] - b[d])^2 end
  return s end

print(("loaded %d players, %d free columns"):format(N, D))

-- 2. ridge -------------------------------------------------------------------
local function solve(A, b)
  local n = #b
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
    local piv = A[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c + 1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, n do A[r][k] = A[r][k] - f * A[c][k] end
        b[r] = b[r] - f * b[c] end end end
  local x = {}
  for r = n, 1, -1 do
    local s = b[r]
    for k = r + 1, n do s = s - A[r][k] * x[k] end
    local piv = A[r][r]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[r] = s / piv end
  return x end

local function ridgeFit(X, Y, lam)
  local n = #X
  local my = 0; for _, y in ipairs(Y) do my = my + y end; my = my / n
  local mx = {}
  for d = 1, D do
    local s = 0; for _, x in ipairs(X) do s = s + x[d] end; mx[d] = s / n end
  local C = {}
  for k = 1, n do
    local c = {}
    for d = 1, D do c[d] = X[k][d] - mx[d] end
    C[k] = c end
  local A, b = {}, {}
  for p = 1, D do A[p], b[p] = {}, 0 end
  for p = 1, D do
    for q = p, D do
      local s = 0
      for k = 1, n do s = s + C[k][p] * C[k][q] end
      A[p][q], A[q][p] = s, s end
    A[p][p] = A[p][p] + lam
    for k = 1, n do b[p] = b[p] + C[k][p] * (Y[k] - my) end end
  local w = solve(A, b)
  return function(x)
    local s = my
    for d = 1, D do s = s + w[d] * (x[d] - mx[d]) end
    return s end end

local function tune(X, Y, label)
  local best, bestErr = 10, math.huge
  for _, lam in ipairs{3, 30, 100} do
    local err = 0
    for i = 1, #X do
      local XX, YY = {}, {}
      for j = 1, #X do if j ~= i then XX[#XX+1], YY[#YY+1] = X[j], Y[j] end end
      err = err + math.abs(ridgeFit(XX, YY, lam)(X[i]) - Y[i]) end
    err = err / #X
    if err < bestErr then best, bestErr = lam, err end end
  print(("  %-5s ridge lambda=%-4s LOO MAE=%.2f"):format(
    label, tostring(best), bestErr))
  return best end

-- 3. labelling -----------------------------------------------------------------
local LI, LX, LO, LA, isLab = {}, {}, {}, {}, {}
local TO, TA = {}, {}
local function buy(i)
  if isLab[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)            -- oracle rows are 0-based
  isLab[i] = true
  if type(g["OVR+"]) == "number" and type(g["Age-"]) == "number" then
    TO[i], TA[i] = g["OVR+"], g["Age-"]
    LI[#LI+1], LX[#LX+1], LO[#LO+1], LA[#LA+1] = i, Z[i], g["OVR+"], g["Age-"]
  end end

-- 3a. diverse seeding (k-means++)
local near, picked = {}, {}
local first = ezr.rand(N)
picked[first] = true; buy(first)
for i = 1, N do near[i] = dist2(Z[i], Z[first]) end
for _ = 2, DIVERSE do
  local tot = 0
  for i = 1, N do if not picked[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, N do
    if not picked[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = N, 1, -1 do if not picked[i] then pick = i; break end end end
  picked[pick] = true; buy(pick)
  for i = 1, N do
    local dd = dist2(Z[i], Z[pick])
    if dd < near[i] then near[i] = dd end end end
print(("diverse phase labelled %d players"):format(oracle.spent()))

-- Pareto helpers: maximize ovr, minimize age
local function dominates(o1, a1, o2, a2)
  return o1 >= o2 and a1 <= a2 and (o1 > o2 or a1 < a2) end

-- non-dominated sort: returns list of layers (lists of ids)
local function layers(ids, O, A)
  local rest, out = {}, {}
  for _, i in ipairs(ids) do rest[#rest+1] = i end
  while #rest > 0 do
    -- sort by ovr desc, age asc; sweep keeps best (lowest) age seen
    table.sort(rest, function(a, b)
      if O[a] ~= O[b] then return O[a] > O[b] end
      if A[a] ~= A[b] then return A[a] < A[b] end
      return a < b end)
    local front, left = {}, {}
    for _, i in ipairs(rest) do
      local dom = false
      for _, j in ipairs(front) do
        if dominates(O[j], A[j], O[i], A[i]) then dom = true; break end end
      if dom then left[#left+1] = i else front[#front+1] = i end end
    out[#out+1] = front
    rest = left end
  return out end

-- 3b. guided rounds
print("tuning models on the diverse sample:")
local lamO = tune(LX, LO, "OVR+")
local lamA = tune(LX, LA, "Age-")

local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local mO, mA = ridgeFit(LX, LO, lamO), ridgeFit(LX, LA, lamA)
  local PO, PA, cand = {}, {}, {}
  for i = 1, N do
    if not isLab[i] then
      PO[i], PA[i] = mO(Z[i]), mA(Z[i])
      cand[#cand+1] = i end end
  if #cand == 0 then break end
  -- labelled players join with their true goals: a candidate only
  -- counts if it is predicted to beat what we already know
  local O, A, ids = {}, {}, {}
  for _, i in ipairs(cand) do O[i], A[i] = PO[i], PA[i]; ids[#ids+1] = i end
  for _, i in ipairs(LI) do O[i], A[i] = TO[i], TA[i]; ids[#ids+1] = i end
  local want = math.min(ROUND, BUDGET - oracle.spent())
  local got = 0
  for _, layer in ipairs(layers(ids, O, A)) do
    local fresh = {}
    for _, i in ipairs(layer) do if not isLab[i] then fresh[#fresh+1] = i end end
    table.sort(fresh, function(a, b)
      if A[a] ~= A[b] then return A[a] < A[b] end
      return a < b end)
    -- spread picks over the age range of this layer
    local need = want - got
    if #fresh <= need then
      for _, i in ipairs(fresh) do buy(i); got = got + 1 end
    else
      local took = {}
      for k = 0, need - 1 do
        local j = need == 1 and 1 or
                  1 + math.floor(k * (#fresh - 1) / (need - 1) + 0.5)
        while took[j] and j < #fresh do j = j + 1 end
        if not took[j] then took[j] = true; buy(fresh[j]); got = got + 1 end
      end end
    if got >= want then break end end
  if got == 0 then break end
  print(("  round %d: bought %d (spent %d / %d)"):format(
    round, got, oracle.spent(), BUDGET)) end

-- 4. the verified front ---------------------------------------------------------
local front = layers(LI, TO, TA)[1]
table.sort(front, function(a, b)
  if TA[a] ~= TA[b] then return TA[a] < TA[b] end
  if TO[a] ~= TO[b] then return TO[a] > TO[b] end
  return a < b end)

local function col(nm)
  for d = 1, D do if XN[d] == nm then return d end end end
local cP, cS, cD = col"PAC", col"SHO", col"DRI"

print(("\nBest trade-offs between rating and youth (%d labelled players checked)")
  :format(#LI))
print("Nobody else we labelled is both better-rated AND at least as young:")
print(("  %5s %5s %5s %5s %5s %5s"):format("row","Age","OVR","PAC","SHO","DRI"))
for _, i in ipairs(front) do
  print(("  %5d %5s %5s %5s %5s %5s"):format(i - 1,
    tostring(TA[i]), tostring(TO[i]),
    tostring(cP and V[i][cP] or "?"), tostring(cS and V[i][cS] or "?"),
    tostring(cD and V[i][cD] or "?"))) end
print("(read top to bottom: each step older buys a higher rating)")

local lay2 = layers(LI, TO, TA)
print(("\n%d players on the front, %d Pareto layers among labelled players")
  :format(#front, #lay2))
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

local out = {}
for _, i in ipairs(front) do out[#out+1] = tostring(i - 1) end
print('{"front": [' .. table.concat(out, ", ") .. ']}')
