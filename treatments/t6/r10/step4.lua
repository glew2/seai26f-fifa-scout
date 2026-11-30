-- step4.lua: "As new scouting reports come in one at a time, tell me right
-- away if each player is worth a closer look"
-- Same recipe as step1: ezr's acquirer labels players, and an ezr tree learns
-- each player's distance to heaven (d2h: high OVR, young age).
-- The flag threshold is the top 10% of tree guesses over scout1000.
-- Each stream report is then judged on arrival, alone: flag it if the tree's
-- guess is at or below that threshold.
-- (Earlier steps are scripts that run on require, so their few lines are
-- repeated here rather than required.)
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, TOP = 50, 0.10

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

-- 1. explore and learn (as in step1)
local lab  = t:acquirer(BUDGET)
local tree = ezr.Tree(t, lab)

-- 2. calibrate: the guess that marks the best 10% of known players
local guesses = ezr.sorted(ezr.map(t.rows,
                  function(r) return tree:leaf(t, r) end))
local cut = guesses[math.max(1, math.floor(TOP * #guesses))]

-- 3. stream: decide on each report as it arrives
local src, flagged, j = ezr.csv("../../../data/stream_reports.csv"), {}, 0
src()                                            -- skip header
print(("labels spent: %d   flag if guessed d2h <= %.3f"):format(
  oracle.spent(), cut))
print(("%4s %7s %5s"):format("row", "guess", "flag"))
for row in src do
  local g = tree:leaf(t, row)
  local f = g <= cut
  print(("%4d %7.3f %5s"):format(j, g, f and "YES" or "-"))
  if f then flagged[#flagged + 1] = tostring(j) end
  j = j + 1
end
print(("flagged %d of %d reports"):format(#flagged, j))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
