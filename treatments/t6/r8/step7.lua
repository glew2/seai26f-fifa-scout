-- step7.lua: "Show me the best trade-offs between how good and how young"
-- The answer is the Pareto front: players for whom no other labelled player is
-- both at least as highly rated and at least as young (and better on one).
-- (Earlier steps spend all their labels near one "good AND young" ideal when
-- required, which misses the ends of the trade-off, so this reuses ezr directly.)
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
local OVR, AGE = ovr.at, age.at

local id = {} -- row -> row number, counting from 0
for j, row in ipairs(tbl.rows) do id[row] = j - 1 end

local function front(rows)
  local out = {}
  for _, r in ipairs(rows) do
    local beaten = false
    for _, s in ipairs(rows) do
      if s[OVR] >= r[OVR] and s[AGE] <= r[AGE] and
         (s[OVR] > r[OVR] or s[AGE] < r[AGE]) then
        beaten = true
        break end end
    if not beaten then ezr.push(out, r) end end
  return out end

-- Trees grown on resamples of the labels: their mean is the guess, and their
-- spread says how unsure the guess is.
local function forest(lab, at)
  local trees = {}
  for i = 1, 20 do
    local bag = {}
    for j = 1, #lab do bag[j] = lab[ezr.rand(#lab)] end
    trees[i] = ezr.Tree(tbl, bag, function(r) return r[at] end) end
  return function(row)
    local n = ezr.Num()
    for _, t in ipairs(trees) do n:add(t:leaf(tbl, row)) end
    return n.mu, n:div() end end

-- 1. Active learning explores with the first 20 labels.
local lab  = tbl:acquirer(20)
local seen = {}
for _, row in ipairs(lab) do seen[row] = true end

-- 2. Then buy, one at a time, the player who could (optimistically) push the
--    current front out the furthest.
while #lab < 50 do
  local o, a = forest(lab, OVR), forest(lab, AGE)
  local now = front(lab)
  local pick, most = nil, -math.huge
  for _, row in ipairs(tbl.rows) do
    if not seen[row] then
      local om, os = o(row)
      local am, as = a(row)
      local gain = math.huge
      for _, f in ipairs(now) do
        gain = math.min(gain, math.max(
          (om + os - f[OVR]) / (ovr:div() + 1e-32),
          (f[AGE] - am + as) / (age:div() + 1e-32))) end
      if gain > most then pick, most = row, gain end end end
  tbl:disty(pick) -- buys the label
  seen[pick] = true
  ezr.push(lab, pick) end

-- 3. Report, youngest first.
local best = ezr.keysort(front(lab), function(r) return r[AGE] end)

print(("Labels bought: %d of 50\n"):format(oracle.spent()))
print("Best trade-offs found, youngest first:")
print(" row  age  OVR")
local picks = {}
for _, row in ipairs(best) do
  ezr.push(picks, id[row])
  print(("%4d %4d %4d"):format(id[row], row[AGE], row[OVR])) end

print("\nReading the list: each step to an older player buys a higher rating.")
print("No labelled player beats any of these on both age and rating.")
print("Only 50 of the players were labelled, so better trade-offs may exist.")

print('{"front": [' .. table.concat(picks, ", ") .. ']}')
