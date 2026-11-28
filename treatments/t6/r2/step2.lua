-- step2.lua: "Guess a player's overall rating from his stats"
-- Learn a regression tree (ezr's Tree) on fifa1000.csv with OVR+
-- as the target, then walk each new player down to a leaf.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end end

ezr.the.maxd = 8                          -- deeper tree, finer guesses
local Y    = function(r) return r[ovr.at] end
local tree = ezr.Tree(tbl, tbl.rows, Y)

-- training fit, for the scout's peace of mind
local err = ezr.Num()
for _, r in ipairs(tbl.rows) do
  err:add(math.abs(tree:leaf(tbl, r) - Y(r))) end
print(("Trained on %d players; mean abs error on them: %.2f"):format(
  #tbl.rows, err:mid()))

-- guess the new players (skip their header row)
local src, guesses = ezr.csv("../../../data/guess_reports.csv"), {}
src()
print(("%4s %6s"):format("row", "OVR?"))
for r in src do
  local g = math.floor(tree:leaf(tbl, r) * 10 + 0.5) / 10
  guesses[#guesses + 1] = g
  if #guesses <= 10 then
    print(("%4d %6.1f"):format(#guesses - 1, g)) end
end
print(("... %d guesses in all"):format(#guesses))

local out = {}
for j, g in ipairs(guesses) do out[j] = ezr.show(g) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
