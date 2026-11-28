-- step1.lua: "Find me unusually good young players"
-- Spend 40 labels on ezr's active learner, grow a tree on them,
-- use the tree to rank the unlabelled rest, label its top 10,
-- then report the best 10 of all 50 labelled rows.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

local lab = tbl:acquirer(40)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end

local tree = ezr.Tree(tbl, lab)
tree:show(tbl)

local rest = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
local guess = ezr.slice(ezr.keysort(rest,
                function(r) return tree:leaf(tbl, r) end), 1, 10)
for _, r in ipairs(guess) do lab[#lab+1] = r end

local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local ovr, age = tbl.cols.y[1].at, tbl.cols.y[2].at
if tbl.cols.y[1].name ~= "OVR+" then ovr, age = age, ovr end

print(("\nlabels spent: %d"):format(oracle.spent()))
print("rank  row  OVR+  Age-   d2h")
local picks = {}
for k, r in ipairs(best) do
  picks[k] = idx[r]
  print(("%4d %4d %5s %5s %5.2f"):format(k, idx[r],
        tostring(r[ovr]), tostring(r[age]), tbl:disty(r)))
end
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
