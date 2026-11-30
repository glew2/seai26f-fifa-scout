-- step1.lua: "Find me unusually good young players"
-- Goals: high OVR+ and low Age-. Both are expensive, so we buy at most 50:
--   1. label 20 random players (an unbiased picture of what is "usual")
--   2. repeatedly fit a ridge model on the free columns, then label the
--      most promising unseen players (with a small bonus for novelty)
--   3. report the 10 best players whose goals we have actually verified
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET, WARM, BATCH, LAMBDA, NOVELTY = 50, 20, 5, 3, 0.08

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))
local N   = #tbl.rows

-- features: standardized x columns, plus a bias-free copy for distances
local X = {}
for r = 1, N do
  X[r] = {}
  for j, c in ipairs(tbl.cols.x) do
    local v, sd = tbl.rows[r][c.at], c:div()
    X[r][j] = (v == "?" or sd == 0) and 0 or (v - c.mu) / sd end end
local P = #tbl.cols.x

local labelled, order = {}, {}
local function buy(r)
  if labelled[r] or #order >= BUDGET then return end
  local got = oracle.label(r - 1) -- oracle counts data rows from 0
  labelled[r] = {ovr = got["OVR+"], age = got["Age-"]}
  order[#order+1] = r end

-- 1. warm start
local all = {}
for r = 1, N do all[r] = r end
local mixed = ezr.shuffle(all)
for k = 1, WARM do buy(mixed[k]) end

-- "usual" is defined by the random sample only, so later (biased) picks
-- do not move the goal posts
local OVR, AGE = ezr.Num("OVR+"), ezr.Num("Age-")
for _, r in ipairs(order) do
  OVR:add(labelled[r].ovr); AGE:add(labelled[r].age) end

-- distance to heaven (best OVR, youngest); 0 is best
local function d2h(ovr, age)
  local a, b = 1 - OVR:norm(ovr), AGE:norm(age)
  return math.sqrt((a*a + b*b) / 2) end

-- solve A w = b by Gaussian elimination with partial pivoting
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local best = i
    for k = i+1, n do
      if math.abs(A[k][i]) > math.abs(A[best][i]) then best = k end end
    A[i], A[best], b[i], b[best] = A[best], A[i], b[best], b[i]
    for k = i+1, n do
      local f = A[k][i] / A[i][i]
      for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
      b[k] = b[k] - f * b[i] end end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i+1, n do s = s - A[i][j] * w[j] end
    w[i] = s / A[i][i] end
  return w end

-- ridge regression of one goal on the labelled rows
local function ridge(key)
  local mean, xbar = 0, {}
  for _, r in ipairs(order) do mean = mean + labelled[r][key] / #order end
  for j = 1, P do
    xbar[j] = 0
    for _, r in ipairs(order) do xbar[j] = xbar[j] + X[r][j] / #order end end
  local A, b = {}, {}
  for i = 1, P do
    A[i], b[i] = {}, 0
    for j = 1, P do A[i][j] = (i == j) and LAMBDA or 0 end end
  for _, r in ipairs(order) do
    local y = labelled[r][key] - mean
    for i = 1, P do
      local xi = X[r][i] - xbar[i]
      b[i] = b[i] + xi * y
      for j = 1, P do A[i][j] = A[i][j] + xi * (X[r][j] - xbar[j]) end end end
  local w = solve(A, b)
  return function(r)
    local s = mean
    for j = 1, P do s = s + w[j] * (X[r][j] - xbar[j]) end
    return s end end

-- how far is row r from everything we have already labelled?
local function novelty(r)
  local lo = math.huge
  for _, s in ipairs(order) do
    lo = math.min(lo, tbl:distx(tbl.rows[r], tbl.rows[s])) end
  return lo end

-- 2. model-guided search
while #order < BUDGET do
  local fo, fa = ridge("ovr"), ridge("age")
  local pool, score = {}, {}
  for r = 1, N do
    if not labelled[r] then
      pool[#pool+1] = r
      score[r] = d2h(fo(r), fa(r)) - NOVELTY * novelty(r) end end
  pool = ezr.keysort(pool, function(r) return score[r] end)
  for k = 1, math.min(BATCH, #pool) do buy(pool[k]) end end

-- 3. report
local ranked = ezr.keysort(order, function(r)
  return d2h(labelled[r].ovr, labelled[r].age) end)

-- "expected OVR at this age", a straight line fitted on the random sample
local sxy, sxx = 0, 0
for k = 1, WARM do
  local g = labelled[order[k]]
  sxy = sxy + (g.age - AGE.mu) * (g.ovr - OVR.mu)
  sxx = sxx + (g.age - AGE.mu)^2 end
local slope = sxx > 0 and sxy / sxx or 0

print(("Players: %d. Labels bought: %d of %d."):format(N, oracle.spent(), BUDGET))
print(("Typical player (random sample of %d): OVR %.1f, age %.1f"):format(
  WARM, OVR.mu, AGE.mu))
print("\nBest young players found (all ratings and ages verified):")
print("rank   row  age  OVR  vs.typical-for-age  d2h")
local picks = {}
for k = 1, 10 do
  local r = ranked[k]
  local g = labelled[r]
  local extra = g.ovr - (OVR.mu + slope * (g.age - AGE.mu))
  picks[k] = r - 1
  print(("%4d %5d %4d %4d %+19.1f  %.3f"):format(
    k, r - 1, g.age, g.ovr, extra, d2h(g.ovr, g.age))) end

print("\nNote: only the labelled players were verified; others may be as good.")
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
