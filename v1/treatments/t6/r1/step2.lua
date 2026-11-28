-- step2.lua: "Guess a player's overall rating from his stats"
-- Grow an ezr regression tree that predicts OVR+ from the x columns
-- (the stats), check it on a holdout, then guess OVR+ for new reports.
local ezr = require"ezr"

ezr.the.maxd, ezr.the.leaf = 8, 4      -- deeper tree, finer guesses

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr = tbl.cols.y[1]
local Y   = function(r) return r[ovr.at] end

-- quick honesty check: train on half, mean abs error on the other half
local rows  = ezr.shuffle(tbl.rows)
local n     = math.floor(#rows / 2)
local train, test = ezr.slice(rows, 1, n), ezr.slice(rows, n + 1)
local t0  = ezr.Tree(tbl, train, Y)
local err = ezr.adds(ezr.map(test, function(r)
              return math.abs(t0:leaf(tbl, r) - Y(r)) end))
print(("holdout: train=%d test=%d  MAE(OVR+)=%.2f  sd(OVR+)=%.2f")
      :format(#train, #test, err.mu, ovr:div()))

-- final model on all 1000 players
local t = ezr.Tree(tbl, tbl.rows, Y)

-- guess the new reports (skip their header)
local src, guesses = ezr.csv("../../../data/guess_reports.csv"), {}
src()
for r in src do guesses[#guesses+1] = ezr.round(t:leaf(tbl, r), 1) end

print(("%5s %6s"):format("row", "guess"))
for j = 1, math.min(10, #guesses) do
  print(("%5d %6s"):format(j - 1, ezr.show(guesses[j])))
end
print(("... %d guesses in all"):format(#guesses))

print('{"guesses": [' .. table.concat(ezr.map(guesses, tostring), ", ") .. ']}')
