-- step2.lua: "Guess a player's overall rating from his stats"
-- Label a random spread of 50 players, grow ezr's tree on OVR+
-- alone, then walk each new report down the tree to its leaf mean.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end

-- a random spread, not just the good ones, since we must guess everyone
local lab = ezr.some(tbl.rows, 50)
for _, r in ipairs(lab) do tbl:label(r) end

local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(tbl, lab, Y)
tree:show(tbl)

local guesses = {}
local src = ezr.csv("../../../data/guess_reports.csv")
src() -- skip header
for r in src do
  guesses[#guesses+1] = ezr.round(tree:leaf(tbl, r), 1)
end

print(("\nlabels spent: %d"):format(oracle.spent()))
print("first guesses:")
for k = 1, math.min(10, #guesses) do
  print(("%4d %6s"):format(k - 1, tostring(guesses[k])))
end
print('{"guesses": [' .. table.concat(guesses, ", ") .. ']}')
