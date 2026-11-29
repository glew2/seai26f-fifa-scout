-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- A trade-off list is a Pareto front over two goals: high OVR+ and low
-- Age-. A player is on the front if no other player is at least as
-- good on both goals and strictly better on one.
-- Plan (at most 50 labels):
--  1. Seed: label 20 random players. This gives the models an unbiased
--     view of the whole file.
--  2. Loop, 5 labels per round:
--     a. Fit ridge regressions for OVR and for Age on the labelled
--        players. Lambda is chosen by leave-one-out error, and that
--        error (the MAE) is also kept.
--     b. Predict both goals for every unlabelled player. Make each
--        prediction optimistic by one MAE (higher OVR, lower Age).
--        Keep only the players whose optimistic point is NOT
--        dominated by the true front of the labelled players. Only
--        those players could still join the front.
--     c. Sort the survivors into Pareto layers by their predicted
--        values. Starting from layer 1, take 5 players spread along
--        the age axis, and buy their labels.
--  3. The answer is the Pareto front of the labelled players, which
--     uses true values only. It is listed from youngest to best rated.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local SEED   = 20
local STEP   = 5

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(PATH) do
  if not header then header = r else rows[#rows+1] = r end end
local xat = {}
for j, name in ipairs(header) do
  if not tostring(name):find"[+-]$" then xat[#xat+1] = j end end
local D = #xat
print(("loaded %d players, %d free columns"):format(#rows, D))

local mu, sd = {}, {}
for d, j in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[j]) == "number" then s, n = s + r[j], n + 1 end end
  mu[d] = n > 0 and s / n or 0
  local q = 0
  for _, r in ipairs(rows) do
    local v = type(r[j]) == "number" and r[j] or mu[d]
    q = q + (v - mu[d])^2 end
  sd[d] = math.sqrt(q / math.max(1, #rows - 1))
  if sd[d] < 1e-9 then sd[d] = 1 end end

local F = {}
for i, r in ipairs(rows) do
  local v = {}
  for d, j in ipairs(xat) do
    local x = type(r[j]) == "number" and r[j] or mu[d]
    v[d] = (x - mu[d]) / sd[d] end
  F[i] = v end

-- ridge regression --------------------------------------------------------
local function solve(A, b, n)
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12; A[c][c] = piv end
    for r = c + 1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        local Ar, Ac = A[r], A[c]
        for k = c, n do Ar[k] = Ar[k] - f * Ac[k] end
        b[r] = b[r] - f * b[c] end end end
  local w = {}
  for c = n, 1, -1 do
    local s = b[c]
    for k = c + 1, n do s = s - A[c][k] * w[k] end
    w[c] = s / A[c][c] end
  return w end

local function ridge(X, Y, lam)
  local n = D + 1
  local A, b = {}, {}
  for r = 1, n do
    A[r] = {}; b[r] = 0
    for c = 1, n do A[r][c] = 0 end end
  for i, v in ipairs(X) do
    local x = {1}
    for d = 1, D do x[d+1] = v[d] end
    for r = 1, n do
      local xr, Ar = x[r], A[r]
      b[r] = b[r] + xr * Y[i]
      for c = 1, n do Ar[c] = Ar[c] + xr * x[c] end end end
  for r = 2, n do A[r][r] = A[r][r] + lam end
  A[1][1] = A[1][1] + 1e-6
  local w = solve(A, b, n)
  return function(v)
    local s = w[1]
    for d = 1, D do s = s + w[d+1] * v[d] end
    return s end end

local function fit(X, Y)
  local best
  for _, lam in ipairs{3, 10, 30, 100} do
    local err = 0
    for i = 1, #X do
      local XX, YY = {}, {}
      for j = 1, #X do
        if j ~= i then XX[#XX+1] = X[j]; YY[#YY+1] = Y[j] end end
      err = err + math.abs(ridge(XX, YY, lam)(X[i]) - Y[i]) end
    err = err / #X
    if not best or err < best.err then best = {lam = lam, err = err} end end
  local lo, hi = math.huge, -math.huge
  for _, y in ipairs(Y) do lo, hi = math.min(lo, y), math.max(hi, y) end
  local f = ridge(X, Y, best.lam)
  return function(v) return math.max(lo - 5, math.min(hi + 5, f(v))) end,
         best.err, best.lam end

-- pareto helpers (o: maximize, a: minimize) ------------------------------
local function dominates(o1, a1, o2, a2)
  return o1 >= o2 and a1 <= a2 and (o1 > o2 or a1 < a2) end

local function front(pts) -- pts: list of {o=,a=,...}; returns non-dominated
  local out = {}
  for _, p in ipairs(pts) do
    local dom = false
    for _, q in ipairs(pts) do
      if q ~= p and dominates(q.o, q.a, p.o, p.a) then dom = true; break end end
    if not dom then out[#out+1] = p end end
  return out end

-- labelling --------------------------------------------------------------
local labO, labA, labelled, order = {}, {}, {}, {}
local function buy(i)
  if labelled[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)
  labelled[i] = true
  if type(g["OVR+"]) == "number" and type(g["Age-"]) == "number" then
    labO[i], labA[i] = g["OVR+"], g["Age-"]
    order[#order+1] = i end end

local function trueFront()
  local pts = {}
  for _, i in ipairs(order) do pts[#pts+1] = {i = i, o = labO[i], a = labA[i]} end
  return front(pts) end

-- 1. seed
local all = {}
for i = 1, #rows do all[i] = i end
for _, i in ipairs(ezr.some(all, SEED)) do buy(i) end
print(("seed: %d random players labelled"):format(oracle.spent()))

-- 2. rounds
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local X, YO, YA = {}, {}, {}
  for _, i in ipairs(order) do
    X[#X+1], YO[#YO+1], YA[#YA+1] = F[i], labO[i], labA[i] end
  local pO, eO, lO = fit(X, YO)
  local pA, eA, lA = fit(X, YA)
  local tf = trueFront()

  local cands = {}
  for i = 1, #rows do
    if not labelled[i] then
      local o, a = pO(F[i]), pA(F[i])
      local oo, aa = o + eO, a - eA
      local dom = false
      for _, q in ipairs(tf) do
        if dominates(q.o, q.a, oo, aa) then dom = true; break end end
      if not dom then cands[#cands+1] = {i = i, o = o, a = a} end end end
  if #cands == 0 then -- nothing promising left: fall back to all unlabelled
    for i = 1, #rows do
      if not labelled[i] then
        cands[#cands+1] = {i = i, o = pO(F[i]), a = pA(F[i])} end end end
  if #cands == 0 then break end

  local want = math.min(STEP, BUDGET - oracle.spent())
  local picks, rest = {}, cands
  while #picks < want and #rest > 0 do
    local layer = ezr.keysort(front(rest), function(p) return p.a end)
    local need = want - #picks
    if #layer <= need then
      for _, p in ipairs(layer) do picks[#picks+1] = p end
    else -- spread evenly along the age axis
      for k = 1, need do
        local at = need == 1 and 1 or
                   1 + math.floor((k - 1) * (#layer - 1) / (need - 1) + 0.5)
        picks[#picks+1] = layer[at] end end
    local inl = {}
    for _, p in ipairs(layer) do inl[p] = true end
    local r2 = {}
    for _, p in ipairs(rest) do if not inl[p] then r2[#r2+1] = p end end
    rest = r2 end

  local b4 = oracle.spent()
  for _, p in ipairs(picks) do buy(p.i) end
  print(("round %d: OVR MAE %.2f (lam %s), Age MAE %.2f (lam %s), %d candidates, bought %d, front now %d")
    :format(round, eO, lO, eA, lA, #cands, oracle.spent() - b4, #trueFront()))
  if oracle.spent() == b4 then break end end
assert(oracle.spent() <= BUDGET, "over budget")
print(("total labels spent: %d"):format(oracle.spent()))

-- 3. answer ---------------------------------------------------------------
local tf = ezr.keysort(trueFront(), function(p) return p.a * 1000 - p.o end)
print("\nBest trade-offs between rating and youth (Pareto front, youngest first):")
print(("  %6s %5s %5s   %s"):format("row", "Age", "OVR", "note"))
for k, p in ipairs(tf) do
  local note = ""
  if k == 1 then note = "youngest choice"
  elseif k == #tf then note = "highest rated" end
  if k > 1 then
    local prev = tf[k-1]
    note = note .. (note ~= "" and "; " or "") ..
      ("+%d OVR for +%d yrs"):format(p.o - prev.o, p.a - prev.a) end
  print(("  %6d %5s %5s   %s"):format(p.i - 1, tostring(p.a), tostring(p.o), note)) end
print(("\n(every other labelled player is beaten on both counts by someone above; %d of %d labelled players are on the list)")
  :format(#tf, #order))

local out = {}
for _, p in ipairs(tf) do out[#out+1] = tostring(p.i - 1) end
print('{"front": [' .. table.concat(out, ", ") .. ']}')
