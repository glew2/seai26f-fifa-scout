-- step4.lua: "As new reports come in one at a time, tell me right away if
-- each player is worth a closer look"
-- Earlier steps are scripts, not modules: requiring them would run them and
-- spend the budget. So, as step1 does, spend the labels on ezr's active
-- learner and grow a tree on them. That tree guesses each player's distance
-- to heaven (d2h: high OVR, low Age). The cut-off is the best 20% of tree
-- guesses over scout1000. Each stream report is then judged on arrival
-- against that fixed cut-off, so a decision never depends on later reports.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

-- 1. active learning on the whole budget, then a tree on the labels (as step1)
local lab  = tbl:acquirer(50)
local tree = ezr.Tree(tbl, lab)
print("Tree learned from the labelled players:")
tree:show(tbl)
print(("\nLabels spent: %d"):format(oracle.spent()))

-- 2. threshold: best 20% of the tree's guesses over the known pool
local preds = ezr.sorted(ezr.map(tbl.rows, function(r) return tree:leaf(tbl, r) end))
local thr   = preds[math.max(1, math.floor(0.2 * #preds))]
print(("Flag a report if its guessed d2h <= %.3f"):format(thr))

-- 3. stream: decide on each report as it arrives
local it = ezr.csv("../../../data/stream_reports.csv")
it() -- header
local flagged, n = {}, -1
print("\n row  guessD2h  flag")
for row in it do
  n = n + 1
  local g = tree:leaf(tbl, row)
  local yes = g <= thr
  if yes then flagged[#flagged+1] = n end
  print(("%4d %9.3f  %s"):format(n, g, yes and "LOOK" or "-"))
end
print(("\nFlagged %d of %d reports"):format(#flagged, n + 1))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
