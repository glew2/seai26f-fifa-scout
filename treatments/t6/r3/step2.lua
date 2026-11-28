-- step2.lua: "Guess a player's overall rating from his stats"
-- Grow a regression tree on fifa1000.csv (target OVR+), check
-- it on a holdout, then guess OVR+ for each guess_reports row.
-- step1.lua runs and prints when required, so this file uses
-- ezr directly instead.
local ezr = require"ezr"

ezr.the.maxd = 8  -- deeper than the default, for regression

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end end
local Y = function(r) return r[ovr] end

-- holdout check: train on 80%, measure mean abs error on 20%
local rows  = ezr.shuffle(tbl.rows)
local n     = math.floor(0.8 * #rows)
local t     = ezr.Tree(tbl, ezr.slice(rows, 1, n), Y)
local err   = ezr.Num()
for _, r in ipairs(ezr.slice(rows, n + 1)) do
  err:add(math.abs(t:leaf(tbl, r) - r[ovr])) end
print(("holdout: %d test rows, mean abs error %.2f"):format(
  err.n, err.mu))

-- final model on all rows
t = ezr.Tree(tbl, tbl.rows, Y)

local guesses, src, first = {}, ezr.csv("../../../data/guess_reports.csv"), true
print(("%-5s %6s"):format("row", "OVR?"))
for r in src do
  if first then first = false else
    local g = ezr.round(t:leaf(tbl, r), 1)
    print(("%-5d %6s"):format(#guesses, ezr.show(g)))
    guesses[#guesses + 1] = tostring(g) end end

print('{"guesses": [' .. table.concat(guesses, ", ") .. ']}')
