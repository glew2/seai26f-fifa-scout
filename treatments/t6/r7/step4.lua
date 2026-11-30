-- step4.lua: "Tell me right away if each new player is worth a closer look"
-- Worth a look = predicted to be as good and young (step1's d2h) as the best
-- 10% of the players known so far.
-- Earlier steps export no functions (requiring them would rerun them and spend
-- labels), so this reuses step1's learner and step2's keeper rule and ridge.
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

-- 1. labels: 25 from step1's active learner (good players), 25 at random (typical)
local lab, seen = tbl:acquirer(25), {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(ezr.shuffle(tbl.rows)) do
  if #lab < 50 and not seen[r] then
    tbl:disty(r) -- buys the label
    ezr.push(lab, r) end end

-- 2. ridge regression, fitted separately for keepers and outfield players
local function keeper(row) return row[at["PAC"]] == row[at["GK Diving"]] end

local gkCols, outCols = {}, {}
for _, c in ipairs(tbl.cols.x) do
  local gk = c.name:find"^GK " ~= nil
  if gk or c.name == "Reactions" then ezr.push(gkCols, c) end
  if not gk then ezr.push(outCols, c) end end

local function solve(A, b)
  local n, x = #b, {}
  for i = 1, n do
    for k = i + 1, n do
      local f = A[k][i] / A[i][i]
      for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
      b[k] = b[k] - f * b[i] end end
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    x[i] = s / A[i][i] end
  return x end

local function fit(goal, gk, lambda, skip)
  local cols = gk and gkCols or outCols
  local rows = {}
  for _, r in ipairs(lab) do
    if r ~= skip and keeper(r) == gk then ezr.push(rows, r) end end
  if #rows == 0 then
    local mu = tbl.cols.all[goal].mu
    return function() return mu end end
  local function z(r, c) return (r[c.at] - c.mu) / (c:div() + 1e-32) end
  local ybar = ezr.sum(rows, function(r) return r[goal] end) / #rows
  local xbar, A, b = {}, {}, {}
  for j, c in ipairs(cols) do
    xbar[j] = ezr.sum(rows, function(r) return z(r, c) end) / #rows
    A[j], b[j] = {}, 0
    for k = 1, #cols do A[j][k] = j == k and lambda or 0 end end
  for _, r in ipairs(rows) do
    local d = {}
    for j, c in ipairs(cols) do d[j] = z(r, c) - xbar[j] end
    for j = 1, #cols do
      b[j] = b[j] + d[j] * (r[goal] - ybar)
      for k = 1, #cols do A[j][k] = A[j][k] + d[j] * d[k] end end end
  local beta = solve(A, b)
  return function(q)
    local out = ybar
    for j, c in ipairs(cols) do out = out + beta[j] * (z(q, c) - xbar[j]) end
    return out end end

-- pick each goal's ridge penalty by leave-one-out error
local function model(goal)
  local best = ezr.least()
  for _, lambda in ipairs{1, 3, 10, 30} do
    best{ezr.sum(lab, function(r)
      return math.abs(fit(goal, keeper(r), lambda, r)(r) - r[goal])
    end) / #lab, lambda} end
  local err, lambda = unpack(best())
  local f = {[true] = fit(goal, true, lambda), [false] = fit(goal, false, lambda)}
  return function(q) return f[keeper(q)](q) end, err end

local ovr, ovrErr = model(OVR)
local age, ageErr = model(AGE)

-- predicted goals go into a copy of the row, so nothing is ever bought for it
local function score(q)
  local r = ezr.copy(q)
  r[OVR], r[AGE] = ovr(q), age(q)
  return tbl:disty(r), r[OVR], r[AGE] end

-- 3. the bar: predicted scores of the scouted players (predictions vs predictions)
local pool = ezr.map(tbl.rows, function(r) return (score(r)) end)
table.sort(pool)

print(("Labels bought: %d. Typical miss (left-out players): OVR %.1f, age %.1f years.")
      :format(oracle.spent(), ovrErr, ageErr))
print("These are estimates to guide scouting, not confirmed ratings or ages.\n")
print("Reports flagged as they arrive:")
print(" row  est.OVR  est.age    d2h    bar")

-- 4. one report at a time: decide, then add it to what we have seen
local flagged, n = {}, -1
local reports = ezr.csv("../../../data/stream_reports.csv")
reports() -- header
for q in reports do
  n = n + 1
  local d, o, a = score(q)
  local bar = pool[math.floor(0.10 * #pool)]
  if d <= bar then
    ezr.push(flagged, n)
    print(("%4d  %7.1f  %7.1f  %.3f  %.3f"):format(n, o, a, d, bar)) end
  ezr.push(pool, d)
  table.sort(pool) end

print(("\n%d of %d reports are worth a closer look."):format(#flagged, n + 1))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
