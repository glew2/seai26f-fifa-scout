-- step2.lua: "Guess a player's overall rating from his stats"
-- Buy OVR+ for 50 randomly chosen players. Pick the free columns
-- that correlate best with OVR+ and fit a small ridge regression
-- on them. Then predict OVR+ for every row of guess_reports.csv.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local BUDGET, K, LAMBDA = 50, 5, 1

-- 1. label a random spread of players
local ids = {}
for j = 1, #tbl.rows do ids[j] = j end
local X, Y = {}, {}
for _, j in ipairs(ezr.some(ids, BUDGET)) do
  X[#X+1] = tbl.rows[j]
  Y[#Y+1] = oracle.label(j - 1)["OVR+"] end
local ys = ezr.adds(Y)

-- 2. top-K x columns by |correlation| with OVR+
local function stats(c)
  local xs = ezr.adds(ezr.map(X, function(r) return r[c.at] end))
  local s = 0
  for k, r in ipairs(X) do s = s + (r[c.at] - xs.mu) * (Y[k] - ys.mu) end
  local r = s / ((#X - 1) * (xs:div() + 1e-32) * (ys:div() + 1e-32))
  return {c = c, mu = xs.mu, sd = xs:div() + 1e-32, r = r} end
local feats = ezr.slice(ezr.keysort(ezr.map(tbl.cols.x, stats),
                function(f) return -math.abs(f.r) end), 1, K)

-- 3. ridge regression on standardized features (intercept unpenalized)
local function row2v(r)
  local v = {1}
  for _, f in ipairs(feats) do v[#v+1] = (r[f.c.at] - f.mu) / f.sd end
  return v end
local n = K + 1
local A, b = {}, {}
for p = 1, n do A[p] = {}; b[p] = 0
  for q = 1, n do A[p][q] = (p == q and p > 1) and LAMBDA or 0 end end
for k, r in ipairs(X) do
  local v = row2v(r)
  for p = 1, n do
    b[p] = b[p] + v[p] * Y[k]
    for q = 1, n do A[p][q] = A[p][q] + v[p] * v[q] end end end
for p = 1, n do                                    -- gauss-jordan
  local piv = p
  for q = p + 1, n do
    if math.abs(A[q][p]) > math.abs(A[piv][p]) then piv = q end end
  A[p], A[piv], b[p], b[piv] = A[piv], A[p], b[piv], b[p]
  for q = 1, n do
    if q ~= p then
      local m = A[q][p] / A[p][p]
      for s = p, n do A[q][s] = A[q][s] - m * A[p][s] end
      b[q] = b[q] - m * b[p] end end end
local w = {}
for p = 1, n do w[p] = b[p] / A[p][p] end

local function predict(r)
  local v, y = row2v(r), 0
  for p = 1, n do y = y + w[p] * v[p] end
  return y end

-- 4. report fit, then guess the new players
local err = 0
for k, r in ipairs(X) do err = err + math.abs(predict(r) - Y[k]) end
print(("labels spent: %d"):format(oracle.spent()))
for _, f in ipairs(feats) do
  print(("feature %-16s corr %.3f"):format(f.c.name, f.r)) end
print(("train MAE: %.2f"):format(err / #X))

local guesses, first = {}, true
for r in ezr.csv("../../../data/guess_reports.csv") do
  if first then first = false else
    guesses[#guesses+1] = ezr.round(predict(r), 2) end end
for k = 1, math.min(10, #guesses) do
  print(("guess row %3d  OVR+ %.2f"):format(k - 1, guesses[k])) end
print('{"guesses": [' .. table.concat(ezr.map(guesses, tostring), ", ") .. ']}')
