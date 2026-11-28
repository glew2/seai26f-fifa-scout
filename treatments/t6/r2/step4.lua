-- step4.lua: "As new reports come in, tell me right away if each one is worth a look"
-- Earlier steps are scripts, not modules (requiring them reruns them and spends budget),
-- so this reuses the same ezr calls as step1: acquirer labels good players, Tree learns
-- what "good" looks like. Each streamed report is walked down that tree once, on arrival,
-- and flagged if its predicted d2h is in the best 10% of the 1000 known players' predictions.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local lab  = tbl:acquirer(50)   -- all 50 labels, steered toward good players
local tree = ezr.Tree(tbl, lab)
tree:show(tbl)

-- cutoff from free columns only: predicted d2h over all 1000 known players
local preds = ezr.sorted(ezr.map(tbl.rows,
                function(r) return tree:leaf(tbl, r) end))
local cut = preds[math.max(1, math.floor(0.10 * #preds))]

print(("\nlabels spent: %d   flag if predicted d2h <= %.2f"):format(oracle.spent(), cut))
print(" row  pred  flag")
local flagged, src, i = {}, ezr.csv("../../../data/stream_reports.csv"), 0
src() -- skip header
for r in src do            -- one report at a time, in file order
  local p = tree:leaf(tbl, r)
  local yes = p <= cut
  if yes then flagged[#flagged+1] = i end
  if yes or i < 10 then
    print(("%4d %5.2f  %s"):format(i, p, yes and "LOOK" or "-")) end
  i = i + 1
end
print(("flagged %d of %d reports"):format(#flagged, i))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
