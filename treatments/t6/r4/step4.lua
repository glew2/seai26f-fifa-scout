-- step4.lua: "As new scouting reports come in one at a time, tell me right
-- away if each player is worth a closer look"
-- Spend the whole 50-label budget with ezr's active learner (as in step1),
-- grow an ezr Tree on distance-to-heaven (high OVR, low Age) from those
-- labels, and set the bar at the best 20% of the tree's guesses over all
-- of scout1000. Each stream report is then guessed on arrival and flagged
-- at once if it clears the bar. Stream rows are never labelled.
-- (step1-3 are scripts that spend their own labels, so ezr is reused
-- directly instead of requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local lab  = t:acquirer(50)              -- 50 labels, best first
local tree = ezr.Tree(t, lab)
tree:show(t)
print(("\nlabels spent: %d"):format(oracle.spent()))

-- bar: best 20% of guessed d2h over the 1,000 known players (no labels)
local g   = ezr.sorted(ezr.map(t.rows,
              function(r) return tree:leaf(t, r) end))
local bar = g[math.max(1, math.floor(0.2 * #g))]
print(("flag bar: guessed d2h <= %.3f\n"):format(bar))

-- stream: decide on each report as it arrives
local src, flagged, n = ezr.csv("../../../data/stream_reports.csv"), {}, 0
src() -- header
for r in src do
  local guess = tree:leaf(t, r)
  if guess <= bar then
    flagged[#flagged+1] = n
    print(("report %3d  guess d2h %.3f  -> closer look"):format(n, guess)) end
  n = n + 1 end

print(("\nflagged %d of %d reports"):format(#flagged, n))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
