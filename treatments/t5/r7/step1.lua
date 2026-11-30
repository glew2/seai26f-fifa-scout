-- step1.lua: "Find me unusually good young players"
-- 1) ezr active learning spends part of the budget exploring.
-- 2) A ridge regression on the free columns guesses OVR and Age for everyone;
--    we buy the most promising guesses, refit, and repeat.
-- 3) Picks come only from players whose labels we actually bought.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA    = "../../../data/scout1000.csv"
local BUDGET  = 50
local EXPLORE = 24
local BATCH   = 3
local LAMBDA  = 10

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(DATA))
tbl.model = oracle.model

local id = {}
for k, r in ipairs(tbl.rows) do id[r] = k - 1 end

local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y end
  if y.name == "Age-" then age = y end
end

-- standardized free columns (stats over all players)
local Z = {}
for _, r in ipairs(tbl.rows) do
  local z = {}
  for j, c in ipairs(tbl.cols.x) do
    local v = r[c.at]
    z[j] = v == "?" and 0 or (v - c.mu) / (c:div() + 1e-32)
  end
  Z[r] = z
end

-- solve A w = b (A is symmetric positive definite)
local function solve(A, b)
  local n = #b
  for p = 1, n do
    for i = p + 1, n do
      local f = A[i][p] / A[p][p]
      for j = p, n do A[i][j] = A[i][j] - f * A[p][j] end
      b[i] = b[i] - f * b[p]
    end
  end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * w[j] end
    w[i] = s / A[i][i]
  end
  return w
end

local function ridge(lab, goal)
  local n, m = #tbl.cols.x, #lab
  local mx, my = {}, 0
  for j = 1, n do mx[j] = 0 end
  for _, r in ipairs(lab) do
    my = my + r[goal.at] / m
    for j = 1, n do mx[j] = mx[j] + Z[r][j] / m end
  end
  local A, b = {}, {}
  for i = 1, n do
    A[i], b[i] = {}, 0
    for j = 1, n do A[i][j] = i == j and LAMBDA or 0 end
  end
  for _, r in ipairs(lab) do
    local d = {}
    for j = 1, n do d[j] = Z[r][j] - mx[j] end
    for i = 1, n do
      b[i] = b[i] + d[i] * (r[goal.at] - my)
      for j = 1, n do A[i][j] = A[i][j] + d[i] * d[j] end
    end
  end
  local w = solve(A, b)
  return function(r)
    local s = my
    for j = 1, n do s = s + w[j] * (Z[r][j] - mx[j]) end
    return s
  end
end

-- distance to the ideal (high OVR, low age) for guessed goal values
local function guessd2h(o, a)
  local u = math.abs(ovr:norm(o) - ovr.heaven)
  local v = math.abs(age:norm(a) - age.heaven)
  local p = ezr.the.p
  return ((u ^ p + v ^ p) / 2) ^ (1 / p)
end

-- phase 1: explore
local lab = tbl:acquirer(EXPLORE)
local bought = {}
for _, r in ipairs(lab) do tbl:disty(r); bought[r] = true end

-- phase 2: exploit the surrogate
while oracle.spent() < BUDGET do
  local fo, fa = ridge(lab, ovr), ridge(lab, age)
  local todo, score = {}, {}
  for _, r in ipairs(tbl.rows) do
    if not bought[r] then
      todo[#todo + 1] = r
      score[r] = guessd2h(fo(r), fa(r))
    end
  end
  todo = ezr.keysort(todo, function(r) return score[r] end)
  local take = math.min(BATCH, BUDGET - oracle.spent(), #todo)
  if take < 1 then break end
  for k = 1, take do
    local r = todo[k]
    tbl:label(r)
    bought[r] = true
    lab[#lab + 1] = r
  end
end

-- results
local best = ezr.keysort(lab, function(r) return tbl:disty(r) end)

local meanO, meanA = 0, 0
for _, r in ipairs(lab) do
  meanO = meanO + r[ovr.at] / #lab
  meanA = meanA + r[age.at] / #lab
end

print("Unusually good young players (high OVR, low age)")
print(("Labels bought: %d of %d players"):format(oracle.spent(), #tbl.rows))
print(("Average labelled player: OVR %.1f, age %.1f"):format(meanO, meanA))
print("d2h = distance to the ideal player (0 is best)")
print("beaten_by = labelled players at least as good AND as young, better in one")
print("")
print(("%4s %5s %4s %4s %6s %10s"):format(
  "rank", "row", "OVR", "age", "d2h", "beaten_by"))

local picks = {}
for k = 1, math.min(10, #best) do
  local r = best[k]
  local beaten = 0
  for _, s in ipairs(lab) do
    if s[ovr.at] >= r[ovr.at] and s[age.at] <= r[age.at]
       and (s[ovr.at] > r[ovr.at] or s[age.at] < r[age.at]) then
      beaten = beaten + 1
    end
  end
  picks[k] = id[r]
  print(("%4d %5d %4d %4d %6.3f %10d"):format(
    k, id[r], r[ovr.at], r[age.at], tbl:disty(r), beaten))
end

print("")
print("Caution: only labelled players are ranked; unlabelled ones may be as good.")
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
