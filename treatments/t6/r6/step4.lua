-- step4.lua: "Tell me right away if each new player is worth a closer look"
-- "Worth it" = the guessed d2h (high OVR+, low Age-, as in step1) ranks in the
-- best 10% of all the players seen so far. The 50 labels come from active
-- learning (step1), and leave-one-out error picks the guesser (step2).
-- (Earlier steps are scripts with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local lab = tbl:acquirer(50)
local Y = tbl:Y()

local function treeGuesser(rows)
  local tree = ezr.Tree(tbl, rows)
  return function(row) return tree:leaf(tbl, row) end end

local function knnGuesser(k)
  return function(rows)
    return function(row)
      local near = ezr.keysort(rows, function(r) return tbl:distx(row, r) end)
      local total, weights = 0, 0
      for _, r in ipairs(ezr.slice(near, 1, k)) do
        local w = 1 / (tbl:distx(row, r)^2 + 1e-6)
        total, weights = total + w * Y(r), weights + w end
      return total / weights end end end

local best, bestName, bestErr = nil, nil, math.huge
local function try(name, guesser)
  local err = 0
  for i, row in ipairs(lab) do
    local others = ezr.copy(lab)
    table.remove(others, i)
    err = err + math.abs(guesser(others)(row) - Y(row)) end
  err = err / #lab
  if err < bestErr then best, bestName, bestErr = guesser, name, err end end

try("tree", treeGuesser)
for _, k in ipairs{3, 5, 7, 11} do try(k .. "-nn", knnGuesser(k)) end
local guess = best(lab)

-- The yardstick: guesses for the unlabelled scout players
local labelled, seen = {}, {}
for _, row in ipairs(lab) do labelled[row] = true end
for _, row in ipairs(tbl.rows) do
  if not labelled[row] then ezr.push(seen, guess(row)) end end
table.sort(seen)

print(("Guesser: %s (leave-one-out d2h error %.3f; %d labels spent)")
      :format(bestName, bestErr, oracle.spent()))
print("Lower d2h is better. Flag a report if it is in the best 10% seen so far.\n")
print("report  guessed d2h    bar  decision")

local reports = ezr.csv("../../../data/stream_reports.csv")
reports() -- skip the header
local flagged, n = {}, 0
for row in reports do
  local d = guess(row)
  -- add this report to what we have seen, then set the bar
  local at = 1
  while seen[at] and seen[at] < d do at = at + 1 end
  table.insert(seen, at, d)
  local bar = seen[math.ceil(0.1 * #seen)]
  local yes = d <= bar
  if yes then ezr.push(flagged, n) end
  print(("%6d  %11.3f  %5.3f  %s"):format(n, d, bar, yes and "LOOK CLOSER" or "pass"))
  io.flush()
  n = n + 1 end

print(("\n%d of %d reports flagged. These are guesses from the free stats, not known ratings.")
      :format(#flagged, n))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
