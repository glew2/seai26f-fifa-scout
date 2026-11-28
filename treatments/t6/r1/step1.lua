-- step1.lua: "Find me unusually good young players"
-- Label 40 players by active learning (ezr acquirer), grow a tree on
-- those labels, use the tree to rank the 960 unlabelled players, buy
-- the top 10 of that ranking, then report the 10 best labelled players.
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows, idx = {}, {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
for j = 2, #rows do idx[rows[j]] = j - 2 end
tbl.model = oracle.model

local check = 10
local lab   = tbl:acquirer(ezr.the.budget - check)      -- 40 labels

local tree, seen, rest = ezr.Tree(tbl, lab), {}, {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
local top = ezr.slice(ezr.keysort(rest,
              function(r) return tree:leaf(tbl, r) end), 1, check)
for _, r in ipairs(top) do lab[#lab+1] = r end           -- 10 more labels

local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)

print("Labelled players: " .. oracle.spent())
print("Tree learned from the first 40 labels:")
tree:show(tbl)
print("\nTop 10 young high-rated players (best first):")
print(("%5s %6s %5s %6s"):format("row", "OVR+", "Age-", "d2h"))
local ovr, age = tbl.cols.y[1].at, tbl.cols.y[2].at
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end
local picks = {}
for _, r in ipairs(best) do
  picks[#picks+1] = idx[r]
  print(("%5d %6s %5s %6.3f"):format(idx[r], tostring(r[ovr]),
        tostring(r[age]), tbl:disty(r)))
end
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
