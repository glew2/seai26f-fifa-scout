-- step1.lua: "Find me unusually good young players"
-- Spend 40 labels on ezr's active learner, grow a tree on them,
-- use the tree to rank the unlabelled rest, label its top 10,
-- then report the best 10 labelled players (high OVR, low Age).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local rowid = {}
for j, r in ipairs(tbl.rows) do rowid[r] = j - 1 end

-- 1. active learning: 40 labels
local lab = tbl:acquirer(40)

-- 2. tree on labelled rows; rank unlabelled rows; label top 10
local tree, seen = ezr.Tree(tbl, lab), {}
for _, r in ipairs(lab) do seen[r] = true end
local guess = ezr.keysort(tbl.rows, function(r) return tree:leaf(tbl, r) end)
for _, r in ipairs(guess) do
  if oracle.spent() >= 50 then break end
  if not seen[r] then seen[r] = true; ezr.push(lab, r); tbl:disty(r) end end

print("Tree learned from the first 40 labels:")
tree:show(tbl)

-- 3. best 10 labelled players
local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end end

print(("\nLabels spent: %d"):format(oracle.spent()))
print("rank   row   OVR   Age   d2h")
local picks = {}
for k, r in ipairs(best) do
  picks[k] = rowid[r]
  print(("%4d %5d %5s %5s %5.2f"):format(
    k, rowid[r], ezr.show(r[ovr]), ezr.show(r[age]), tbl:disty(r)))
end
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
