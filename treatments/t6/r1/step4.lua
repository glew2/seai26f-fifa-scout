-- step4.lua: "As new reports come in one at a time, tell me right away
-- if each player is worth a closer look"
-- Label 50 scout1000 players by active learning (ezr acquirer, as in
-- step1), grow an ezr Tree on their distance-to-heaven, then fix a bar:
-- the best 20% of the tree's guesses over the 1000 known players.
-- Each streamed report is walked down the tree on arrival (free columns
-- only, no labels needed) and flagged if its guess clears that bar.
-- (Earlier steps are scripts that spend budget when required, so we
-- reuse ezr directly in the same style rather than requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
tbl.model = oracle.model

local lab  = tbl:acquirer(ezr.the.budget)                 -- 50 labels
local tree = ezr.Tree(tbl, lab)
local guess = function(r) return tree:leaf(tbl, r) end

-- the bar: 20th percentile of guessed d2h over the known pool
local g   = ezr.sorted(ezr.map(tbl.rows, guess))
local bar = g[math.max(1, math.floor(0.2 * #g))]

print("Labelled players: " .. oracle.spent())
print("Tree learned from the labels:")
tree:show(tbl)
print(("\nFlag a report when its guessed d2h <= %.3f (best 20%% of pool)"):format(bar))

local flagged, n, first = {}, 0, true
print(("\n%5s %7s %s"):format("row", "d2h~", "decision"))
for r in ezr.csv("../../../data/stream_reports.csv") do
  if first then first = false else
    local d, yes = guess(r), nil
    yes = d <= bar
    if yes then flagged[#flagged+1] = n end
    if n < 20 then
      print(("%5d %7.3f %s"):format(n, d, yes and "LOOK CLOSER" or "pass")) end
    n = n + 1 end end

print(("\nReports seen: %d, flagged: %d"):format(n, #flagged))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
