-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So, like step1/step4/step6, this file calls ezr
-- directly. It spends all 50 labels on ezr's active learner, which steers
-- toward high OVR+ and low Age-. Among the labelled players it keeps the
-- Pareto front: players that no other labelled player beats on both
-- goals, meaning nobody else is at least as good and at least as young,
-- and strictly better on one of the two.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local BUDGET = 50

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

-- 1. active learning (as in step4/step6)
local lab = tbl:acquirer(BUDGET)

-- 2. non-dominated labelled players
local function dominates(a, b)
  return a[ovr] >= b[ovr] and a[age] <= b[age]
     and (a[ovr] > b[ovr] or a[age] < b[age]) end
local front = {}
for _, r in ipairs(lab) do
  local beaten = false
  for _, s in ipairs(lab) do
    if s ~= r and dominates(s, r) then beaten = true; break end end
  if not beaten then front[#front+1] = r end end
front = ezr.keysort(front, function(r) return r[age] * 1000 - r[ovr] end)

-- 3. report, youngest first
print(("labels spent: %d"):format(oracle.spent()))
print(("labelled players: %d, on the trade-off front: %d"):format(
      #lab, #front))
print("  row  OVR+  Age-   d2h")
local rows = {}
for k, r in ipairs(front) do
  rows[k] = idx[r]
  print(("%5d %5s %5s  %.3f"):format(idx[r], tostring(r[ovr]),
        tostring(r[age]), tbl:disty(r))) end
print('{"front": [' .. table.concat(rows, ", ") .. ']}')
