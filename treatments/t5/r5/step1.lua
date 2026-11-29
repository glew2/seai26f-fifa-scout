-- step1.lua : "Find me unusually good young players"
-- Active learning with ezr: spend at most 50 labels, then report the
-- 10 best players (high OVR+, low Age-) among those we actually labelled.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local FIRST  = 38   -- labels for the acquire phase; the rest confirm tree picks

ezr.srand(ezr.the.seed)

-- 1. load all rows (goals are "?")
local tbl = ezr.Tbl(ezr.csv(FILE))
tbl.model = oracle.model

-- remember each row's position in the file (0-based data rows)
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

local function colAt(name)
  for j, s in ipairs(tbl.cols.names) do if s == name then return j end end end
local OVR, AGE = colAt"OVR+", colAt"Age-"

print(("loaded %d players, %d free columns, %d goals"):format(
  #tbl.rows, #tbl.cols.x, #tbl.cols.y))

-- 2. active learning: cull the pool toward the good pole
local lab = tbl:acquirer(FIRST)
print(("acquire phase labelled %d players (oracle spent %d)"):format(
  #lab, oracle.spent()))

-- 3. learn a tree from the labels, use it to rank the unlabelled rest
local tree = ezr.Tree(tbl, lab)
print("\nTree learned from labelled players (d2h: 0 = best):")
tree:show(tbl)

local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local rest = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
rest = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)

-- 4. spend what is left of the budget on the tree's favourites
local left = BUDGET - oracle.spent()
for j = 1, math.min(left, #rest) do
  if oracle.spent() >= BUDGET then break end
  tbl:disty(rest[j])           -- buys the label
  lab[#lab+1] = rest[j]
end
print(("\ntotal labels bought: %d / %d"):format(oracle.spent(), BUDGET))

-- 5. rank everything we know for sure, best first
local ranked = ezr.keysort(lab, tbl:Y())
local picks = {}
print("\nTop 10 young high-rated players (verified by oracle):")
print(("%4s %6s %5s %5s %6s %5s %5s %5s"):format(
  "rank","row","OVR","Age","d2h","PAC","SHO","DRI"))
for j = 1, math.min(10, #ranked) do
  local r = ranked[j]
  picks[#picks+1] = idx[r]
  print(("%4d %6d %5s %5s %6.3f %5s %5s %5s"):format(
    j, idx[r], tostring(r[OVR]), tostring(r[AGE]), tbl:disty(r),
    tostring(r[colAt"PAC"]), tostring(r[colAt"SHO"]),
    tostring(r[colAt"DRI"])))
end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
