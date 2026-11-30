-- step7.lua: "Show me the best trade-offs between how good a player is and how young he is"
-- Best trade-off list (Pareto front): nobody else is at least as good AND at
-- least as young, while being strictly better on one of the two.
-- Earlier steps export no functions (requiring them would rerun them and spend
-- labels), so this reuses step1's setup and ezr's learner and distance.
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local id, REACT = {}, nil
for n, row in ipairs(tbl.rows) do id[row] = n - 1 end
for j, name in ipairs(tbl.cols.names) do
  if name == "Reactions" then REACT = j end end
local OVR, AGE = tbl.cols.y[1].at, tbl.cols.y[2].at

-- 1. first 20 labels: ezr's active learner
local lab, seen = tbl:acquirer(20), {}
for _, r in ipairs(lab) do seen[r] = true end

-- 2. guess from the 3 most similar labelled players; OVR is also shifted by
--    the difference in Reactions, so unusually strong players can stand out
local function slope()
  local x = ezr.adds(ezr.map(lab, REACT))
  local y = ezr.adds(ezr.map(lab, OVR))
  local xy = ezr.sum(lab, function(r) return (r[REACT] - x.mu) * (r[OVR] - y.mu) end)
  return xy / ((x.m2 > 0) and x.m2 or 1) end

local function guess(q, b)
  local near = ezr.slice(ezr.keysort(lab, function(r) return tbl:distx(q, r) end), 1, 3)
  return {row = q,
    [OVR] = ezr.sum(near, function(r) return r[OVR] + b * (q[REACT] - r[REACT]) end) / #near,
    [AGE] = ezr.sum(near, function(r) return r[AGE] end) / #near} end

-- how far a player rises above the best known player who is no older
local function gain(p, front)
  local bar = ezr.adds(ezr.map(lab, OVR)).mu - 15
  for _, f in ipairs(front) do
    if f[AGE] <= p[AGE] and f[OVR] > bar then bar = f[OVR] end end
  return p[OVR] - bar end

-- 3. spend the rest, 3 at a time, on players likely to extend the list
while #lab < 50 do
  local b, pool = slope(), {}
  for _, r in ipairs(tbl.rows) do
    if not seen[r] then ezr.push(pool, guess(r, b)) end end
  local front, picks = ezr.copy(lab), {}
  for _ = 1, math.min(3, 50 - #lab) do
    local best = ezr.least()
    for _, p in ipairs(pool) do
      if not seen[p.row] then best{-gain(p, front), p} end end
    local p = best()[2]
    seen[p.row] = true
    ezr.push(front, p)
    ezr.push(picks, p.row) end
  for _, r in ipairs(picks) do
    tbl:disty(r) -- buys the label
    ezr.push(lab, r) end end

-- 4. keep the labelled players that nobody beats on both counts
local function beats(a, b)
  return a[OVR] >= b[OVR] and a[AGE] <= b[AGE] and
         (a[OVR] > b[OVR] or a[AGE] < b[AGE]) end

local front = {}
for _, r in ipairs(lab) do
  local beaten = false
  for _, other in ipairs(lab) do
    if beats(other, r) then beaten = true end end
  if not beaten then ezr.push(front, r) end end
front = ezr.keysort(front, function(r) return r[AGE] end)

print(("Labels bought: %d. Best trade-offs found, youngest first:"):format(oracle.spent()))
print(" row  age  OVR")
local rows = {}
for _, r in ipairs(front) do
  ezr.push(rows, id[r])
  print(("%4d %4d %4d"):format(id[r], r[AGE], r[OVR])) end
print("\nEach step down the list trades some youth for a higher rating.")
print("Only the labelled players were compared, so an unlabelled player could still beat these.")

print('{"front": [' .. table.concat(rows, ", ") .. ']}')
