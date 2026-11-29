-- step4.lua: "As new scouting reports come in one at a time, tell me
-- right away if each player is worth a closer look"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So, like step1, this file calls ezr directly:
-- spend all 50 labels on ezr's active learner, grow a tree on them, and
-- set the bar at the tree's top-20% predicted distance-to-heaven over
-- scout1000. Then stream the reports in file order, and flag each one
-- whose predicted d2h clears that bar the moment it arrives.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local BUDGET, TOP = 50, 0.2

-- 1. active learning, then a tree on the labels (as in step1)
local lab  = tbl:acquirer(BUDGET)
local tree = ezr.Tree(tbl, lab)
local function guess(r) return tree:leaf(tbl, r) end

-- 2. the bar: predicted d2h of the best TOP fraction of scout1000
local preds = ezr.sorted(ezr.map(tbl.rows, guess))
local bar   = preds[math.max(1, math.floor(TOP * #preds))]

print(("labels spent: %d"):format(oracle.spent()))
print(("tree learned from %d labels; flag if predicted d2h <= %.3f"):format(
      #lab, bar))
print("  row  pred d2h  decision")

-- 3. stream the reports, deciding on each as it arrives
local flagged, n, first = {}, 0, true
for r in ezr.csv("../../../data/stream_reports.csv") do
  if first then first = false else
    local p = guess(r)
    if p <= bar then
      flagged[#flagged+1] = n
      print(("%5d    %.3f   closer look"):format(n, p)) end
    n = n + 1 end end

print(("reports seen: %d, flagged: %d"):format(n, #flagged))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
