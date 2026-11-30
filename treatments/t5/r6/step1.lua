-- step1.lua: "Find me unusually good young players"
-- Goals: high OVR+, low Age-. At most 50 players are bought from the oracle.
-- 1. ezr's active learner spends the first labels exploring.
-- 2. A small ridge regression guesses OVR and age from the free columns,
--    and the rest of the budget goes to the most promising unlabelled players.
-- 3. The picks are the 10 labelled players closest to "best OVR, youngest".
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, EXPLORE, BATCH, LAMBDA = 50, 26, 4, 8

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))

-- Label by row number, so identical-looking players are never confused.
local id, bought, lab = {}, {}, {}
for j, row in ipairs(tbl.rows) do id[row] = j - 1 end

tbl.model = true
tbl.label = function(self, row)
  local got = oracle.label(id[row])
  for _, y in ipairs(self.cols.y) do row[y.at] = y:add(got[y.name]) end
  bought[row] = true
  lab[#lab+1] = row
  return row
end

-- 1. explore
tbl:acquirer(EXPLORE)

-- 2. exploit
local function features(row)
  local f = {}
  for k, c in ipairs(tbl.cols.x) do
    local v = row[c.at]
    f[k] = v == "?" and 0 or (v - c.mu) / (c:div() + 1e-32)
  end
  return f
end

local X = {}
for _, row in ipairs(tbl.rows) do X[row] = features(row) end

local function solve(A, b)
  local n = #b
  for p = 1, n do
    for r = p + 1, n do
      local m = A[r][p] / A[p][p]
      for c = p, n do A[r][c] = A[r][c] - m * A[p][c] end
      b[r] = b[r] - m * b[p]
    end
  end
  local w = {}
  for r = n, 1, -1 do
    local s = b[r]
    for c = r + 1, n do s = s - A[r][c] * w[c] end
    w[r] = s / A[r][r]
  end
  return w
end

local function ridge(rows, at)
  local n, d = #rows, #tbl.cols.x
  local ybar, xbar = 0, {}
  for k = 1, d do xbar[k] = 0 end
  for _, row in ipairs(rows) do
    ybar = ybar + row[at] / n
    for k = 1, d do xbar[k] = xbar[k] + X[row][k] / n end
  end
  local A, b = {}, {}
  for i = 1, d do
    A[i], b[i] = {}, 0
    for j = 1, d do A[i][j] = i == j and LAMBDA or 0 end
  end
  for _, row in ipairs(rows) do
    local z = {}
    for k = 1, d do z[k] = X[row][k] - xbar[k] end
    for i = 1, d do
      b[i] = b[i] + z[i] * (row[at] - ybar)
      for j = 1, d do A[i][j] = A[i][j] + z[i] * z[j] end
    end
  end
  local w = solve(A, b)
  return function(row)
    local s = ybar
    for k = 1, d do s = s + w[k] * (X[row][k] - xbar[k]) end
    return s
  end
end

while #lab < BUDGET do
  local model = {}
  for _, y in ipairs(tbl.cols.y) do model[y.name] = ridge(lab, y.at) end
  local pool, score = {}, {}
  for _, row in ipairs(tbl.rows) do
    if not bought[row] then
      pool[#pool+1] = row
      score[row] = ezr.minkowski(tbl.cols.y, function(y)
        return math.abs(y:norm(model[y.name](row)) - y.heaven) end)
    end
  end
  pool = ezr.keysort(pool, function(row) return score[row] end)
  for j = 1, math.min(BATCH, BUDGET - #lab, #pool) do
    tbl:label(pool[j])
  end
end

-- 3. report
local best = ezr.keysort(lab, function(row) return tbl:disty(row) end)
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
if ovr.name ~= "OVR+" then ovr, age = age, ovr end

-- "Unusual" check: OVR compared with a straight-line trend of OVR on age,
-- fitted to the players we labelled (a biased, strong-leaning sample).
local sxy, sxx = 0, 0
for _, row in ipairs(lab) do
  local da = row[age.at] - age.mu
  sxy = sxy + da * (row[ovr.at] - ovr.mu)
  sxx = sxx + da * da
end
local slope = sxx > 0 and sxy / sxx or 0

print("Unusually good young players (high OVR, low age)")
print(("Labelled %d of %d players (oracle count: %d)."):format(
      #lab, #tbl.rows, oracle.spent()))
print(("Average of labelled players: OVR %.1f, age %.1f"):format(ovr.mu, age.mu))
print("")
print("rank   row  OVR  age  d2h(0=best)  OVR vs. age trend")
local picks = {}
for j = 1, 10 do
  local row = best[j]
  picks[j] = id[row]
  local expected = ovr.mu + slope * (row[age.at] - age.mu)
  print(("%4d %5d %4d %4d %12.3f %+18.1f"):format(
        j, id[row], row[ovr.at], row[age.at], tbl:disty(row),
        row[ovr.at] - expected))
end
print("")
print("Note: these are the best among the labelled players;")
print("unlabelled players were screened only by estimate.")
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
