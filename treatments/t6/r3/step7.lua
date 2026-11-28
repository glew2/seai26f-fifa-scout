-- step7.lua: "Show me the best trade-offs between how good a player is and how young he is"
-- Earlier steps are scripts, not modules: requiring them would run them and
-- spend the budget. So this step repeats step1's labelling plan with the same
-- ezr calls. It spends 40 labels on ezr's active learner and grows a tree on
-- them. The tree ranks the unlabelled rest, and the top of that ranking gets
-- the last 10 labels. Among all 50 labelled players, the best trade-offs are
-- the Pareto front: players that no one else beats on both OVR+ (higher) and
-- Age- (lower) at once.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local rowid = {}
for j, r in ipairs(tbl.rows) do rowid[r] = j - 1 end

local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end end

-- 1. label as step1 does: 40 by active learning, then the tree's top 10
local lab = tbl:acquirer(40)
local tree, seen = ezr.Tree(tbl, lab), {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(ezr.keysort(tbl.rows, function(r) return tree:leaf(tbl, r) end)) do
  if oracle.spent() >= 50 then break end
  if not seen[r] then seen[r] = true; ezr.push(lab, r); tbl:disty(r) end end
print(("Labels spent: %d"):format(oracle.spent()))

-- 2. Pareto front over the labelled players (higher OVR, lower Age)
local function dominates(a, b)
  return a[ovr] >= b[ovr] and a[age] <= b[age]
     and (a[ovr] > b[ovr] or a[age] < b[age]) end

local front = {}
for _, r in ipairs(lab) do
  local beaten = false
  for _, s in ipairs(lab) do
    if dominates(s, r) then beaten = true; break end end
  if not beaten then front[#front+1] = r end end
front = ezr.keysort(front, function(r) return r[age] + r[ovr] / 1000 end)

-- 3. report, youngest first
print("\nBest trade-offs (no labelled player is both better and younger):")
print("   row   OVR   Age   d2h")
local out = {}
for k, r in ipairs(front) do
  out[k] = rowid[r]
  print(("%6d %5s %5s %5.2f"):format(
    rowid[r], ezr.show(r[ovr]), ezr.show(r[age]), tbl:disty(r))) end
print(("\n%d of %d labelled players are on the front"):format(#front, #lab))
print('{"front": [' .. table.concat(out, ", ") .. ']}')
