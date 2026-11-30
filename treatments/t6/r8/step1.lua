-- step1.lua: "Find me unusually good young players"
-- Goals: high OVR+, low Age-. Spend at most 50 labels, then report the 10
-- labelled players nearest to that ideal (smallest disty).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local id = {} -- row -> row number, counting from 0
for j, row in ipairs(tbl.rows) do id[row] = j - 1 end

-- 1. Active learning explores with the first 35 labels.
local lab  = tbl:acquirer(35)
local seen = {}
for _, row in ipairs(lab) do seen[row] = true end

-- 2. Three rounds: grow a tree on the labels so far, then label the 5
--    unseen players that the tree likes best.
for _ = 1, 3 do
  local tree = ezr.Tree(tbl, lab)
  local rest = {}
  for _, row in ipairs(tbl.rows) do
    if not seen[row] then ezr.push(rest, row) end end
  rest = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)
  for _, row in ipairs(ezr.slice(rest, 1, 5)) do
    tbl:disty(row) -- buys the label
    seen[row] = true
    ezr.push(lab, row) end end

-- 3. Report.
local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

print(("Labels bought: %d of 50"):format(oracle.spent()))
print(("Average of the labelled players: OVR %.1f, age %.1f"):format(
      ovr:mid(), age:mid()))
print("\nWhy players look promising (d2h: 0 = ideal young star):")
ezr.Tree(tbl, lab):show(tbl)

print("\nrank   row  OVR  age    d2h")
local picks = {}
for rank, row in ipairs(best) do
  ezr.push(picks, id[row])
  print(("%4d %5d %4d %4d  %5.3f"):format(
        rank, id[row], row[ovr.at], row[age.at], tbl:disty(row))) end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
