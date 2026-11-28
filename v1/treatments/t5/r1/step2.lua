-- step2.lua: "Guess a player's overall rating from his stats"
-- Learn OVR+ from fifa1000.csv. Compare ridge regression, k-nearest
-- neighbours, and their average with 5-fold cross-validation. Refit the
-- best one on all 1000 players and guess OVR+ for each player in
-- guess_reports.csv.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local TRAIN = "../../../data/fifa1000.csv"
local GUESS = "../../../data/guess_reports.csv"
ezr.srand(ezr.the.seed)

local t = ezr.Tbl(ezr.csv(TRAIN))
local ovr
for _, c in ipairs(t.cols.all) do
  if c.name == "OVR+" then ovr = c end end

-- every column except the target is a feature (Age is known, so use it)
local feats = {}
for _, c in ipairs(t.cols.all) do
  if c ~= ovr then feats[#feats + 1] = c end end
local F = #feats

-- z-scored feature vector (a "?" cell becomes 0, i.e. the mean)
local function zvec(r)
  local v = {}
  for j, c in ipairs(feats) do
    local x = r[c.at]
    if type(x) ~= "number" then v[j] = 0
    else v[j] = (x - c.mu) / (c:div() + 1e-32) end end
  return v end

local lo, hi = math.huge, -math.huge
for _, r in ipairs(t.rows) do
  r.z = zvec(r)
  lo = math.min(lo, r[ovr.at]); hi = math.max(hi, r[ovr.at]) end
local function clamp(y) return math.max(lo, math.min(hi, y)) end

---------------------------------------------------------------
-- ridge regression via normal equations + Gaussian elimination
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p = i
    for k = i + 1, n do
      if math.abs(A[k][i]) > math.abs(A[p][i]) then p = k end end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local f = A[k][i] / piv
      if f ~= 0 then
        for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
        b[k] = b[k] - f * b[i] end end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv end
  return x end

local function fitLR(rows, lambda)
  local n = F + 1
  local A, b = {}, {}
  for i = 1, n do
    A[i] = {}; b[i] = 0
    for j = 1, n do A[i][j] = 0 end end
  for _, r in ipairs(rows) do
    local x = { 1 }
    for j = 1, F do x[j + 1] = r.z[j] end
    local y = r[ovr.at]
    for i = 1, n do
      local xi = x[i]
      b[i] = b[i] + xi * y
      local Ai = A[i]
      for j = i, n do Ai[j] = Ai[j] + xi * x[j] end end end
  for i = 1, n do for j = 1, i - 1 do A[i][j] = A[j][i] end end
  for i = 2, n do A[i][i] = A[i][i] + lambda end
  local w = solve(A, b)
  return function(z)
    local s = w[1]
    for j = 1, F do s = s + w[j + 1] * z[j] end
    return clamp(s) end end

---------------------------------------------------------------
-- k nearest neighbours, inverse-distance weighted
local function fitKNN(rows, k)
  return function(z)
    local best = {}
    for _, r in ipairs(rows) do
      local d, rz = 0, r.z
      for j = 1, F do local e = z[j] - rz[j]; d = d + e * e end
      if #best < k or d < best[#best][1] then
        local pos = #best + 1
        while pos > 1 and best[pos - 1][1] > d do pos = pos - 1 end
        table.insert(best, pos, { d, r[ovr.at] })
        if #best > k then best[#best] = nil end end end
    local sw, sy = 0, 0
    for _, p in ipairs(best) do
      local w = 1 / (math.sqrt(p[1]) + 1e-6)
      sw = sw + w; sy = sy + w * p[2] end
    return clamp(sy / sw) end end

local methods = {
  { name = "ridge",  fit = function(rows) return fitLR(rows, 1) end },
  { name = "knn5",   fit = function(rows) return fitKNN(rows, 5) end },
  { name = "blend",  fit = function(rows)
      local a, b = fitLR(rows, 1), fitKNN(rows, 5)
      return function(z) return (a(z) + b(z)) / 2 end end },
}

---------------------------------------------------------------
-- 5-fold cross validation
local rows = ezr.shuffle(t.rows)
local K = 5
print(("players: %d   features: %d   OVR range %d..%d   mean %.1f"):format(
  #t.rows, F, lo, hi, ovr.mu))
print("")
print("5-fold cross-validation (lower error is better):")
print(("%-8s %8s %8s %10s"):format("method", "MAE", "RMSE", "within2"))
local bestM, bestMAE
for _, m in ipairs(methods) do
  local ae, se, near, n = 0, 0, 0, 0
  for f = 1, K do
    local train, test = {}, {}
    for j, r in ipairs(rows) do
      if (j - 1) % K == f - 1 then test[#test + 1] = r
      else train[#train + 1] = r end end
    local g = m.fit(train)
    for _, r in ipairs(test) do
      local e = math.abs(g(r.z) - r[ovr.at])
      ae = ae + e; se = se + e * e; n = n + 1
      if e <= 2 then near = near + 1 end end end
  local mae = ae / n
  print(("%-8s %8.3f %8.3f %9.1f%%"):format(
    m.name, mae, math.sqrt(se / n), 100 * near / n))
  if not bestMAE or mae < bestMAE then bestM, bestMAE = m, mae end end
print("")
print(("chosen: %s (MAE %.3f); baseline guess-the-mean MAE %.3f"):format(
  bestM.name, bestMAE,
  (function()
    local s = 0
    for _, r in ipairs(t.rows) do s = s + math.abs(r[ovr.at] - ovr.mu) end
    return s / #t.rows end)()))

---------------------------------------------------------------
-- refit on everything, guess the new players
local model = bestM.fit(t.rows)
local src, header = ezr.csv(GUESS), nil
header = src()
local guesses = {}
for r in src do guesses[#guesses + 1] = model(zvec(r)) end

print("")
print(("guessed OVR+ for %d new players; first 10:"):format(#guesses))
print(("%5s %7s"):format("row", "OVR?"))
for j = 1, math.min(10, #guesses) do
  print(("%5d %7.2f"):format(j - 1, guesses[j])) end

local parts = {}
for j, g in ipairs(guesses) do parts[j] = ("%.2f"):format(g) end
print('{"guesses": [' .. table.concat(parts, ", ") .. ']}')
