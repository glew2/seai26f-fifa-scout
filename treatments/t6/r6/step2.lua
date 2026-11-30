-- step2.lua: "Guess a player's overall rating from his stats"
-- Label 50 random players, then let leave-one-out error on those labels pick
-- the guesser: an ezr regression tree, or the k nearest labelled players.
-- (step1.lua is a script with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local new = ezr.Tbl(ezr.csv("../../../data/guess_reports.csv"))
local ovr = tbl.cols.y[1]
local function Y(row) return row[ovr.at] end

local lab = ezr.some(tbl.rows, 50)
for _, row in ipairs(lab) do tbl:label(row) end

-- Each guesser: (labelled rows) -> function(row) -> guessed OVR
local function treeGuesser(rows)
  local tree = ezr.Tree(tbl, rows, Y)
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

-- Mean absolute error when each labelled player is guessed from the other 49
local function loo(guesser)
  local err = 0
  for i, row in ipairs(lab) do
    local others = ezr.copy(lab)
    table.remove(others, i)
    err = err + math.abs(guesser(others)(row) - Y(row)) end
  return err / #lab end

local best, bestName, bestErr = nil, nil, math.huge
local function try(name, guesser)
  local err = loo(guesser)
  print(("%-8s leave-one-out mean error: %.2f OVR points"):format(name, err))
  if err < bestErr then best, bestName, bestErr = guesser, name, err end end

try("tree", treeGuesser)
for _, k in ipairs{1, 3, 5, 7, 11} do try(k .. "-nn", knnGuesser(k)) end

print(("\nUsing %s (typical error about %.1f points; %d labels spent)\n")
      :format(bestName, bestErr, oracle.spent()))
local guess, out = best(lab), {}
print("new player  guessed OVR")
for i, row in ipairs(new.rows) do
  out[i] = ("%.1f"):format(guess(row))
  print(("%10d  %11s"):format(i - 1, out[i])) end

print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
