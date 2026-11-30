-- step1.lua: "Find me unusually good young players"
-- Good = high OVR+ and low Age- (ezr's disty: 0 is the ideal).
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local id = {}
for n, row in ipairs(tbl.rows) do id[row] = n - 1 end

-- 1. spend 30 labels on ezr's active learner
local lab = tbl:acquirer(30)
local seen = {}
for _, row in ipairs(lab) do seen[row] = true end

-- 2. spend the last 20 on the rows a tree likes best, regrowing every 5
local tree
while #lab < 50 do
  tree = ezr.Tree(tbl, lab)
  local rest = {}
  for _, row in ipairs(tbl.rows) do
    if not seen[row] then ezr.push(rest, row) end end
  rest = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)
  for _, row in ipairs(ezr.slice(rest, 1, math.min(5, 50 - #lab))) do
    tbl:disty(row) -- buys the label
    seen[row] = true
    ezr.push(lab, row) end end

-- 3. report: what drives the answer, then the ten best labelled players
print("What separates good young players (low d2h is better):")
tree = ezr.Tree(tbl, lab)
tree:show(tbl)

local top = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
if ovr.name ~= "OVR+" then ovr, age = age, ovr end

print(("\nLabelled %d players. Averages among them: OVR %.1f, age %.1f")
      :format(oracle.spent(), ovr.mu, age.mu))
print("(this sample leans toward promising players, not the whole file)\n")
print("rank  row  OVR  age    d2h")
local picks = {}
for rank, row in ipairs(top) do
  ezr.push(picks, id[row])
  print(("%4d %4d %4d %4d  %.3f"):format(
        rank, id[row], row[ovr.at], row[age.at], tbl:disty(row))) end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
