-- step7.lua: "Show me the best trade-offs between how good a player is and how young he is"
-- Earlier steps are scripts, not modules: requiring them would rerun them and
-- spend their budget. So this reuses step4's recipe: ezr's acquirer spends all
-- 50 labels steering toward good (high OVR+, young) players. Among those labelled
-- players, the trade-off list is the Pareto front: players no one else beats on
-- both goals (at least as good on OVR+ and Age-, and strictly better on one).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end end

local lab = tbl:acquirer(50)          -- labelled rows, best d2h first

local function dominates(a, b)
  return a[ovr] >= b[ovr] and a[age] <= b[age]
     and (a[ovr] > b[ovr] or a[age] < b[age]) end

local front = {}
for _, r in ipairs(lab) do
  local beaten = false
  for _, s in ipairs(lab) do
    if dominates(s, r) then beaten = true; break end end
  if not beaten then front[#front+1] = r end end
front = ezr.keysort(front, function(r) return -r[ovr] end)

print(("labels spent: %d"):format(oracle.spent()))
print("best trade-offs (no labelled player is both better and younger):")
print(" row  OVR+  Age-   d2h")
local rows = {}
for k, r in ipairs(front) do
  rows[k] = idx[r]
  print(("%4d %5s %5s %5.2f"):format(idx[r], tostring(r[ovr]),
        tostring(r[age]), tbl:disty(r))) end
print('{"front": [' .. table.concat(rows, ", ") .. ']}')
