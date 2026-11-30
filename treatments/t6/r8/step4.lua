-- step4.lua: "Tell me right away if each new report is worth a closer look"
-- "Worth a closer look" means what it meant in step 1 (good AND young): the
-- player's guessed d2h is as good as the best 10% of guesses for scout1000.
package.path = (arg[0]:gsub("[^/\\]*$", "")) .. "?.lua;" .. package.path
local ezr = require"ezr"

-- Reuse step 1: run it quietly and keep its table and its 50 labelled players,
-- which it hands to ezr.Tree. No further labels are bought here.
local Tree, say, tbl, lab = ezr.Tree, print, nil, nil
ezr.Tree = function(t, rows, ...)
  tbl, lab = t, rows
  return Tree(t, rows, ...) end
print = function() end
require"step1"
print, ezr.Tree = say, Tree

-- Average many trees, each grown on a resample of the labels, for a smoother
-- guess than one tree gives.
local trees = {}
for i = 1, 50 do
  local bag = {}
  for j = 1, #lab do bag[j] = lab[ezr.rand(#lab)] end
  trees[i] = ezr.Tree(tbl, bag) end

local function guess(row)
  return ezr.sum(trees, function(t) return t:leaf(tbl, row) end) / #trees end

-- The bar is fixed before the first report arrives.
local scores = ezr.sorted(ezr.map(tbl.rows, guess))
local bar = scores[math.floor(0.10 * #scores)]

print(("Labels bought: %d of 50 (all from scout1000, via step 1)")
      :format(require"oracle".spent()))
print(("Flag a report if its guessed d2h <= %.3f (0 = ideal young star)\n")
      :format(bar))

local reports = ezr.csv("../../../data/stream_reports.csv")
assert(table.concat(reports(), ",") == table.concat(tbl.cols.names, ","),
       "report columns differ from scout1000.csv")

local flagged, n = {}, 0
for row in reports do
  local d = guess(row)
  local yes = d <= bar
  if yes then ezr.push(flagged, n) end
  print(("report %3d  guessed d2h %.3f  %s"):format(
        n, d, yes and "LOOK CLOSER" or "pass"))
  io.flush()
  n = n + 1 end

print(("\nFlagged %d of %d reports."):format(#flagged, n))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
