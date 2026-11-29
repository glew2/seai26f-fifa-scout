-- step4.lua : "As new scouting reports come in one at a time, tell me right
-- away if each player is worth a closer look"
-- Plan:
--   1. From scout1000.csv (free columns only), pick whom to label:
--      35 diverse players (k-means++ seeding), fit ridge models for OVR+ and
--      Age-, then 15 more players the first model rates best (to sharpen the
--      good end, where the decisions are made).
--   2. Refit ridge regressions (lambda tuned by leave-one-out) for both goals.
--   3. Score = distance to heaven (high OVR, low Age), 0 = best. The flag
--      threshold is fixed in advance from the 1,000 pool players' predicted
--      scores (top 20%), so every decision is immediate and uses no future data.
--   4. Stream the 200 reports one at a time, in file order; decide on each.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local STREAM  = "../../../data/stream_reports.csv"
local BUDGET  = 50
local DIVERSE = 35
local TOPFRAC = 0.20   -- flag reports predicted to be in the pool's best 20%

ezr.srand(ezr.the.seed)

-- 1. load the pool ------------------------------------------------------
local names, pool = nil, {}
for r in ezr.csv(FILE) do
  if not names then names = r else pool[#pool+1] = r end end

local function colAt(nm, hdr)
  for j, s in ipairs(hdr) do if s == nm then return j end end
  return nil end

local XN = {}   -- free column names
for _, s in ipairs(names) do
  if not s:find"[+-]$" then XN[#XN+1] = s end end

local colmean = {}
for _, nm in ipairs(XN) do
  local j, s, n = colAt(nm, names), 0, 0
  for _, r in ipairs(pool) do
    if type(r[j]) == "number" then s, n = s + r[j], n + 1 end end
  colmean[nm] = n > 0 and s / n or 0 end

local function getter(hdr)
  local at = {}
  for _, nm in ipairs(XN) do at[nm] = colAt(nm, hdr) end
  return function(r, nm)
    local j = at[nm]
    local v = j and r[j]
    if type(v) ~= "number" then return colmean[nm] end
    return v end end

local FACE = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK   = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}

local function feats(r, get)
  local out = {}
  for _, nm in ipairs(XN) do out[#out+1] = get(r, nm) end
  local f = {}
  for _, nm in ipairs(FACE) do f[#f+1] = get(r, nm) end
  table.sort(f, function(a, b) return a > b end)
  out[#out+1] = f[1]
  out[#out+1] = (f[1] + f[2] + f[3]) / 3
  local gk = 0
  for _, nm in ipairs(GK) do gk = gk + get(r, nm) end
  out[#out+1] = gk / #GK
  return out end

local gp = getter(names)
local XP = {}
for i, r in ipairs(pool) do XP[i] = feats(r, gp) end
local D = #XP[1]

-- standardize with pool statistics only (the stream is not seen ahead)
local mu, sd = {}, {}
for d = 1, D do
  local s = 0
  for _, x in ipairs(XP) do s = s + x[d] end
  mu[d] = s / #XP
  local v = 0
  for _, x in ipairs(XP) do v = v + (x[d] - mu[d])^2 end
  sd[d] = math.sqrt(v / (#XP - 1)) + 1e-9 end
local function z(x)
  local o = {}
  for d = 1, D do o[d] = (x[d] - mu[d]) / sd[d] end
  return o end
local ZP = {}
for i, x in ipairs(XP) do ZP[i] = z(x) end

local function dist2(a, b)
  local s = 0
  for d = 1, D do s = s + (a[d] - b[d])^2 end
  return s end

-- 2. models -------------------------------------------------------------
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
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0
    for q = 1, D do
      local s = 0
      for k = 1, n do s = s + (X[k][p]-mx[p]) * (X[k][q]-mx[q]) end
      A[p][q] = s + (p == q and lam or 0) end
    for k = 1, n do b[p] = b[p] + (X[k][p]-mx[p]) * (Y[k]-my) end end
  local w = solve(A, b)
  return function(x)
    local s = my
    for d = 1, D do s = s + w[d] * (x[d] - mx[d]) end
    return s end end

local function tuned(X, Y, label)
  local best, bestErr = 10, math.huge
  for _, lam in ipairs{1, 3, 10, 30, 100, 300} do
    local err = 0
    for i = 1, #X do
      local XX, YY = {}, {}
      for j = 1, #X do if j ~= i then XX[#XX+1], YY[#YY+1] = X[j], Y[j] end end
      err = err + math.abs(ridgeFit(XX, YY, lam)(X[i]) - Y[i]) end
    err = err / #X
    if err < bestErr then best, bestErr = lam, err end end
  print(("  %-5s ridge lambda=%-4s LOO MAE=%.2f"):format(
    label, tostring(best), bestErr))
  return ridgeFit(X, Y, best), bestErr end

-- 3. choose whom to label ---------------------------------------------
local LX, LO, LA, isChosen = {}, {}, {}, {}
local function buy(i)
  if isChosen[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)            -- oracle rows are 0-based
  if type(g["OVR+"]) == "number" and type(g["Age-"]) == "number" then
    isChosen[i] = true
    LX[#LX+1], LO[#LO+1], LA[#LA+1] = ZP[i], g["OVR+"], g["Age-"] end end

-- 3a. diverse seeding (k-means++)
local near, picked = {}, {}
local first = ezr.rand(#ZP)
picked[first] = true; buy(first)
for i = 1, #ZP do near[i] = dist2(ZP[i], ZP[first]) end
local tries = 1
while tries < DIVERSE do
  tries = tries + 1
  local tot = 0
  for i = 1, #ZP do if not picked[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, #ZP do
    if not picked[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = #ZP, 1, -1 do if not picked[i] then pick = i; break end end end
  picked[pick] = true; buy(pick)
  for i = 1, #ZP do
    local d = dist2(ZP[i], ZP[pick])
    if d < near[i] then near[i] = d end end end
print(("loaded %d pool players; diverse phase labelled %d"):format(
  #pool, oracle.spent()))

-- goodness: distance to heaven (high OVR, low Age), 0 = best
local oLo, oHi, aLo, aHi
local function setRanges()
  oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
  for j = 1, #LO do
    oLo, oHi = math.min(oLo, LO[j]), math.max(oHi, LO[j])
    aLo, aHi = math.min(aLo, LA[j]), math.max(aHi, LA[j]) end end
local function d2h(ovr, age)
  local o = math.max(0, math.min(1, (ovr - oLo) / (oHi - oLo + 1e-9)))
  local a = math.max(0, math.min(1, (age - aLo) / (aHi - aLo + 1e-9)))
  return math.sqrt(((1 - o)^2 + a^2) / 2) end

-- 3b. exploit: label the players the first model likes best
print("first-pass models:")
setRanges()
local mO = tuned(LX, LO, "OVR+")
local mA = tuned(LX, LA, "Age-")
local cand = {}
for i = 1, #ZP do
  if not isChosen[i] then cand[#cand+1] = {i, d2h(mO(ZP[i]), mA(ZP[i]))} end end
table.sort(cand, function(a, b) return a[2] < b[2] end)
for _, c in ipairs(cand) do
  if oracle.spent() >= BUDGET then break end
  buy(c[1]) end
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

-- 4. final models and a threshold fixed before the stream starts ------
print("final models:")
setRanges()
local maeO
mO, maeO = tuned(LX, LO, "OVR+")
mA = tuned(LX, LA, "Age-")
local function score(zx) return d2h(mO(zx), mA(zx)), mO(zx), mA(zx) end

local poolScores = {}
for i = 1, #ZP do poolScores[i] = (score(ZP[i])) end
table.sort(poolScores)
local CUT = poolScores[math.max(1, math.floor(TOPFRAC * #poolScores))]
print(("flag rule: predicted d2h <= %.3f (pool's best %d%%)"):format(
  CUT, math.floor(TOPFRAC * 100 + 0.5)))

-- 5. the stream: one report at a time, decide immediately -------------
local shdr, gs, row, flagged = nil, nil, -1, {}
print("\nstream decisions (row: pred OVR, pred Age, d2h -> decision):")
for r in ezr.csv(STREAM) do
  if not shdr then shdr = r; gs = getter(shdr)
  else
    row = row + 1
    local s, po, pa = score(z(feats(r, gs)))
    local yes = s <= CUT
    if yes then flagged[#flagged+1] = row end
    print(("  %4d: OVR~%5.1f Age~%5.1f d2h %.3f -> %s"):format(
      row, po, pa, s, yes and "LOOK CLOSER" or "pass")) end end

print(("\n%d reports read, %d flagged for a closer look; labels spent %d / %d")
  :format(row + 1, #flagged, oracle.spent(), BUDGET))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
