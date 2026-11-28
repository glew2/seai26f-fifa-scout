-- step2.lua: "Guess a player's overall rating from his stats"
-- Plan (budget: at most 50 labels):
--   1. choose whom to label by COVERAGE of the new reports: greedy k-center
--      in ezr's x-space. Each pick is the pool player nearest to the report
--      currently worst covered, so every report has a labelled near neighbour.
--   2. fit OVR+ with ridge regression (two feature sets, several penalties)
--      and with kNN. Choose the model by leave-one-out MAE on the labels.
--   3. predict OVR+ for all 200 reports.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local GPATH  = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

-- load pool (free columns only; goals stay "?")
local tbl = ezr.Tbl(ezr.csv(PATH))
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

-- load new reports (skip their header)
local guessRows, first = {}, true
for r in ezr.csv(GPATH) do
  if first then first = false else guessRows[#guessRows+1] = r end
end
print(("pool %d players, %d new reports"):format(#tbl.rows, #guessRows))

-- impute any "?" in x columns with the pool mean
local function clean(r)
  for _, c in ipairs(tbl.cols.x) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end
for _, r in ipairs(tbl.rows) do clean(r) end
for _, r in ipairs(guessRows) do clean(r) end

--------------------------------------------------------------------------
-- 1. greedy k-center selection over the guess set
--------------------------------------------------------------------------
local G, P = #guessRows, #tbl.rows
local covered = {}          -- distance from each guess row to nearest label
for g = 1, G do covered[g] = math.huge end
local chosen, isChosen = {}, {}

-- cache guess->pool distances lazily per pool row
local function nearestPool(grow)
  local best, bd = nil, math.huge
  for _, r in ipairs(tbl.rows) do
    if not isChosen[r] then
      local d = tbl:distx(grow, r)
      if d < bd then best, bd = r, d end
    end
  end
  return best
end

-- seed: pool row nearest the centroid of the guess rows
local cent = {}
for _, c in ipairs(tbl.cols.x) do
  local s = 0
  for _, r in ipairs(guessRows) do s = s + r[c.at] end
  cent[c.at] = s / G
end
for _, y in ipairs(tbl.cols.y) do cent[y.at] = "?" end

local function choose(r)
  chosen[#chosen+1] = r; isChosen[r] = true
  for g = 1, G do
    local d = tbl:distx(guessRows[g], r)
    if d < covered[g] then covered[g] = d end
  end
end
choose(nearestPool(cent))
while #chosen < BUDGET do
  local worst, wd = 1, -1
  for g = 1, G do if covered[g] > wd then worst, wd = g, covered[g] end end
  local r = nearestPool(guessRows[worst])
  if not r then break end
  choose(r)
end

-- buy the labels
local ys = {}
for k, r in ipairs(chosen) do
  local l = oracle.label(idx[r])
  ys[k] = l["OVR+"]
end
print(("labelled %d players (spent %d of %d)"):format(#chosen, oracle.spent(), BUDGET))

--------------------------------------------------------------------------
-- 2. features
--------------------------------------------------------------------------
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local SIX = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK  = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}

local function engineered(r)
  local v = {}
  for _, n in ipairs(SIX) do v[#v+1] = r[at[n]] end
  local s = {}
  for k = 1, 6 do s[k] = v[k] end
  table.sort(s, function(a, b) return a > b end)
  local f = {}
  for k = 1, 6 do f[#f+1] = v[k] end
  f[#f+1] = s[1]
  f[#f+1] = (s[1] + s[2] + s[3]) / 3
  f[#f+1] = (v[1]+v[2]+v[3]+v[4]+v[5]+v[6]) / 6
  f[#f+1] = r[at["Reactions"]]
  f[#f+1] = r[at["Composure"]]
  local g = 0
  for _, n in ipairs(GK) do g = g + r[at[n]] end
  f[#f+1] = g / #GK
  return f
end

local function full(r)
  local f = engineered(r)
  for _, c in ipairs(tbl.cols.x) do f[#f+1] = r[c.at] end
  return f
end

-- standardize with pool statistics
local function standardizer(feat)
  local n, d = 0, nil
  local mu, m2 = {}, {}
  for _, r in ipairs(tbl.rows) do
    local f = feat(r)
    d = d or #f
    n = n + 1
    for j = 1, d do
      mu[j] = mu[j] or 0; m2[j] = m2[j] or 0
      local delta = f[j] - mu[j]
      mu[j] = mu[j] + delta / n
      m2[j] = m2[j] + delta * (f[j] - mu[j])
    end
  end
  local sd = {}
  for j = 1, d do sd[j] = math.sqrt(m2[j] / (n - 1)) + 1e-9 end
  return function(r)
    local f = feat(r)
    for j = 1, d do f[j] = (f[j] - mu[j]) / sd[j] end
    return f
  end
end

--------------------------------------------------------------------------
-- ridge regression (intercept unpenalized via centering)
--------------------------------------------------------------------------
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p, pv = i, math.abs(A[i][i])
    for k = i + 1, n do
      if math.abs(A[k][i]) > pv then p, pv = k, math.abs(A[k][i]) end
    end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local m = A[k][i] / piv
      if m ~= 0 then
        local Ak, Ai = A[k], A[i]
        for j = i, n do Ak[j] = Ak[j] - m * Ai[j] end
        b[k] = b[k] - m * b[i]
      end
    end
  end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv
  end
  return x
end

local function ridgeFit(X, y, lam, skip)
  local d = #X[1]
  local n, xm, ym = 0, {}, 0
  for j = 1, d do xm[j] = 0 end
  for i = 1, #X do if i ~= skip then
    n = n + 1; ym = ym + y[i]
    for j = 1, d do xm[j] = xm[j] + X[i][j] end
  end end
  ym = ym / n
  for j = 1, d do xm[j] = xm[j] / n end
  local A, b = {}, {}
  for j = 1, d do
    A[j] = {}
    for k = 1, d do A[j][k] = 0 end
    A[j][j] = lam; b[j] = 0
  end
  for i = 1, #X do if i ~= skip then
    local c = {}
    for j = 1, d do c[j] = X[i][j] - xm[j] end
    local yc = y[i] - ym
    for j = 1, d do
      local cj, Aj = c[j], A[j]
      b[j] = b[j] + cj * yc
      for k = j, d do Aj[k] = Aj[k] + cj * c[k] end
    end
  end end
  for j = 1, d do for k = 1, j - 1 do A[j][k] = A[k][j] end end
  local w = solve(A, b)
  local b0 = ym
  for j = 1, d do b0 = b0 - w[j] * xm[j] end
  return function(f)
    local s = b0
    for j = 1, d do s = s + w[j] * f[j] end
    return s
  end
end

--------------------------------------------------------------------------
-- kNN (inverse-distance weighted, ezr distance)
--------------------------------------------------------------------------
local function knnPredict(r, k, skip)
  local t = {}
  for i, c in ipairs(chosen) do
    if i ~= skip then t[#t+1] = {tbl:distx(r, c), ys[i]} end
  end
  table.sort(t, function(a, b) return a[1] < b[1] end)
  local s, w = 0, 0
  for j = 1, math.min(k, #t) do
    local wt = 1 / (t[j][1] + 1e-6)
    s, w = s + wt * t[j][2], w + wt
  end
  return s / w
end

--------------------------------------------------------------------------
-- model selection by leave-one-out MAE
--------------------------------------------------------------------------
local n = #chosen
local candidates = {}
local sets = { {"engineered", standardizer(engineered)},
               {"full",       standardizer(full)} }
local LAMS = {0.3, 1, 3, 10, 30, 100}

for _, s in ipairs(sets) do
  local name, feat = s[1], s[2]
  local X = {}
  for i, r in ipairs(chosen) do X[i] = feat(r) end
  for _, lam in ipairs(LAMS) do
    local err = 0
    for i = 1, n do
      local f = ridgeFit(X, ys, lam, i)
      err = err + math.abs(f(X[i]) - ys[i])
    end
    candidates[#candidates+1] = {mae = err / n,
      name = ("ridge-%s lam=%s"):format(name, ezr.show(lam)),
      make = function()
        local f = ridgeFit(X, ys, lam, nil)
        return function(r) return f(feat(r)) end
      end}
  end
end
for _, k in ipairs({1, 3, 5}) do
  local err = 0
  for i = 1, n do err = err + math.abs(knnPredict(chosen[i], k, i) - ys[i]) end
  candidates[#candidates+1] = {mae = err / n, name = ("knn k=%d"):format(k),
    make = function() return function(r) return knnPredict(r, k, nil) end end}
end

table.sort(candidates, function(a, b) return a.mae < b.mae end)
print("\nleave-one-out MAE on the labelled players:")
for _, c in ipairs(candidates) do
  print(("  %-28s %6.2f"):format(c.name, c.mae))
end
local best = candidates[1]
print(("chosen model: %s (LOO MAE %.2f)"):format(best.name, best.mae))

--------------------------------------------------------------------------
-- 3. guesses
--------------------------------------------------------------------------
local predict = best.make()
local lo, hi = math.huge, -math.huge
for _, y in ipairs(ys) do lo, hi = math.min(lo, y), math.max(hi, y) end
local guesses = {}
for g, r in ipairs(guessRows) do
  local v = predict(r)
  v = math.max(lo - 5, math.min(hi + 5, v))       -- stay near seen range
  guesses[g] = math.floor(v * 10 + 0.5) / 10
end

print("\nfirst 10 guesses:")
print(("%4s %6s %4s %4s %4s %4s %4s %4s"):format(
  "row", "OVR?", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY"))
for g = 1, math.min(10, G) do
  local r = guessRows[g]
  print(("%4d %6.1f %4s %4s %4s %4s %4s %4s"):format(g - 1, guesses[g],
    ezr.show(r[at.PAC]), ezr.show(r[at.SHO]), ezr.show(r[at.PAS]),
    ezr.show(r[at.DRI]), ezr.show(r[at.DEF]), ezr.show(r[at.PHY])))
end

local out = {}
for g = 1, G do out[g] = tostring(guesses[g]) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
