-- step2.lua: "Guess a player's overall rating from his stats"
-- Label 50 typical players, then fit a local ridge regression to them.
-- (step1.lua exports no functions, so this reuses its ezr + oracle setup.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local new = ezr.Tbl(ezr.csv("../../../data/guess_reports.csv"))
tbl.model = oracle.model

local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local OVR = at["OVR+"]

-- 1. whom to label: cluster on the free columns, take each cluster's middle
local function nearest(rows, row)
  local best = ezr.least()
  for _, r in ipairs(rows) do best{tbl:distx(r, row), r} end
  return best()[2] end

local centers = ezr.some(tbl.rows, 50)
for _ = 1, 5 do
  local groups = {}
  for _, row in ipairs(tbl.rows) do
    local c = nearest(centers, row)
    groups[c] = groups[c] or {}
    ezr.push(groups[c], row) end
  centers = ezr.map(centers, function(c)
    return groups[c] and
           nearest(groups[c], tbl:clone(groups[c]):mids()) or c end) end

local lab, seen = {}, {}
for _, row in ipairs(centers) do
  if not seen[row] then
    seen[row] = true
    tbl:disty(row) -- buys the label
    ezr.push(lab, row) end end

-- 2. keepers and outfield players are rated on different stats
local function keeper(row) return row[at["PAC"]] == row[at["GK Diving"]] end

local gkCols, outCols = {}, {}
for _, c in ipairs(tbl.cols.x) do
  local gk = c.name:find"^GK " ~= nil
  if gk or c.name == "Reactions" then ezr.push(gkCols, c) end
  if not gk then ezr.push(outCols, c) end end

-- Gaussian elimination for the (positive definite) ridge equations
local function solve(A, b)
  local n = #b
  for i = 1, n do
    for k = i + 1, n do
      local f = A[k][i] / A[i][i]
      for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
      b[k] = b[k] - f * b[i] end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    x[i] = s / A[i][i] end
  return x end

-- ridge regression, weighting labelled players by closeness to q
local function guess(q, train, h, lambda, skip)
  local cols = keeper(q) and gkCols or outCols
  local X, Y, W, sw, ybar, xbar = {}, {}, {}, 0, 0, {}
  for _, r in ipairs(train) do
    if r ~= skip and keeper(r) == keeper(q) then
      local x = ezr.map(cols, function(c)
        return (r[c.at] - c.mu) / (c:div() + 1e-32) end)
      local w = math.exp(-(tbl:distx(q, r) / h) ^ 2) + 1e-9
      ezr.push(X, x); ezr.push(Y, r[OVR]); ezr.push(W, w)
      sw, ybar = sw + w, ybar + w * r[OVR] end end
  if sw == 0 then return tbl.cols.y[1].mu end
  ybar = ybar / sw
  for j = 1, #cols do
    xbar[j] = 0
    for i = 1, #X do xbar[j] = xbar[j] + W[i] * X[i][j] / sw end end
  local A, b = {}, {}
  for j = 1, #cols do
    A[j], b[j] = {}, 0
    for k = 1, #cols do A[j][k] = j == k and lambda or 0 end end
  for i, x in ipairs(X) do
    local d = {}
    for j = 1, #cols do d[j] = x[j] - xbar[j] end
    for j = 1, #cols do
      b[j] = b[j] + W[i] * d[j] * (Y[i] - ybar)
      for k = 1, #cols do A[j][k] = A[j][k] + W[i] * d[j] * d[k] end end end
  local beta, out = solve(A, b), ybar
  for j, c in ipairs(cols) do
    local z = (q[c.at] - c.mu) / (c:div() + 1e-32)
    out = out + beta[j] * (z - xbar[j]) end
  return math.max(40, math.min(99, out)) end

-- 3. pick the settings by leave-one-out error on the labelled players
local function loo(predict)
  return ezr.sum(lab, function(r)
    return math.abs(predict(r) - r[OVR]) end) / #lab end

local best = ezr.least()
for _, h in ipairs{0.2, 0.3, 0.5, 100} do
  for _, lambda in ipairs{0.1, 0.3, 1, 3, 10} do
    best{loo(function(r) return guess(r, lab, h, lambda, r) end), h, lambda} end end
local err, h, lambda = unpack(best())

local treeErr = loo(function(q)
  local rest = {}
  for _, r in ipairs(lab) do
    if r ~= q then ezr.push(rest, r) end end
  return ezr.Tree(tbl, rest, function(r) return r[OVR] end):leaf(tbl, q) end)

-- 4. report
print(("Labelled %d typical players."):format(oracle.spent()))
print("Typical miss when guessing a labelled player left out of the fit:")
print(("  local ridge %.2f OVR points (settings chosen on this score, so a bit optimistic)")
      :format(err))
print(("  ezr tree    %.2f OVR points"):format(treeErr))

local guesses = ezr.map(new.rows, function(q)
  return ("%.1f"):format(guess(q, lab, h, lambda)) end)

print("\nGuesses for the new players:")
print(" row  guess  keeper")
for i, g in ipairs(guesses) do
  print(("%4d  %5s  %s"):format(i - 1, g, keeper(new.rows[i]) and "yes" or "")) end

print('{"guesses": [' .. table.concat(guesses, ", ") .. ']}')
