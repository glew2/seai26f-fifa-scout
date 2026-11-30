-- step1.lua: "Find me unusually good young players"
-- Goals: high OVR+, low Age-. Spend 40 labels on active learning, then
-- 10 on the unseen players that a tree (grown on those 40) ranks best.
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local id = {}
for n, row in ipairs(tbl.rows) do id[row] = n - 1 end

-- 1. active learning picks whom to label
local lab = tbl:acquirer(40)
local seen = {}
for _, row in ipairs(lab) do seen[row] = true end

-- 2. a tree over those labels ranks everyone else
local tree = ezr.Tree(tbl, lab)
local rest = {}
for _, row in ipairs(tbl.rows) do
  if not seen[row] then ezr.push(rest, row) end end
local guesses = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)

-- 3. buy the most promising guesses, then rank all labelled players
for _, row in ipairs(ezr.slice(guesses, 1, 50 - #lab)) do
  tbl:label(row)
  ezr.push(lab, row) end
local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)

print("Tree learned from the first 40 labels (lower d2h is better):")
tree:show(tbl)

local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
print(("\nBest young players found (%d labels spent; average labelled: OVR %.1f, age %.1f)")
      :format(oracle.spent(), ovr:mid(), age:mid()))
print("rank   row  OVR  Age    d2h")
local picks = {}
for rank, row in ipairs(best) do
  ezr.push(picks, id[row])
  print(("%4d %5d %4d %4d  %5.3f"):format(
    rank, id[row], row[ovr.at], row[age.at], tbl:disty(row))) end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
