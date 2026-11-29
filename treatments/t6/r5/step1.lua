-- step1.lua: "Find me unusually good young players"
-- Spend 40 labels on ezr's active learner, grow a tree on them,
-- use the tree to rank all unlabelled players, buy the top 10
-- of that ranking, and report the 10 best labelled players
-- (by distance to heaven: high OVR+, low Age-).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

local BUDGET, CHECK = 50, 10

-- 1. active learning over the whole pool
local lab = tbl:acquirer(BUDGET - CHECK)

-- 2. tree on labels; rank unlabelled rows by predicted d2h
local tree = ezr.Tree(tbl, lab)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local rest = {}
for _, r in ipairs(tbl.rows) do
  if not seen[r] then rest[#rest+1] = r end end
rest = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)

-- 3. buy labels for the tree's best guesses
for j = 1, math.min(CHECK, #rest) do
  if oracle.spent() >= BUDGET then break end
  tbl:disty(rest[j]); lab[#lab+1] = rest[j] end

-- 4. best 10 labelled players
local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

print(("labels spent: %d"):format(oracle.spent()))
print("rank   row  OVR+  Age-   d2h")
local picks = {}
for k, r in ipairs(best) do
  picks[k] = idx[r]
  print(("%4d %5d %5s %5s  %.3f"):format(k, idx[r],
        tostring(r[ovr]), tostring(r[age]), tbl:disty(r)))
end
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
