-- step2.lua: "Guess a player's overall rating from his stats"
-- Label 50 randomly chosen players (a spread-out sample suits regression
-- better than step1's search for the best), then guess each new player's
-- OVR+ as the distance-weighted mean of his 3 nearest labelled players
-- (ezr's own distx over the free columns).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end

-- 1. label a random sample of 50 players
local lab = ezr.some(tbl.rows, 50)
for _, r in ipairs(lab) do tbl:label(r) end

-- 2. k-nearest-neighbour guess
local function guess(row, k)
  local near = ezr.slice(ezr.keysort(lab, function(r)
    return tbl:distx(row, r) end), 1, k or 3)
  local num, den = 0, 0
  for _, r in ipairs(near) do
    local w = 1 / (tbl:distx(row, r) + 1e-6)
    num, den = num + w * r[ovr], den + w end
  return num / den end

-- 3. sanity check: leave-one-out error on the labelled players
local err = 0
for j, r in ipairs(lab) do
  local keep = lab
  lab = {}
  for i, s in ipairs(keep) do if i ~= j then lab[#lab+1] = s end end
  err = err + math.abs(guess(r) - r[ovr])
  lab = keep end
print(("Labels spent: %d"):format(oracle.spent()))
print(("Leave-one-out mean abs error on OVR+: %.2f"):format(err / #lab))

-- 4. guess the new players
local it = ezr.csv("../../../data/guess_reports.csv")
it() -- header
local out = {}
print("\n row  guessOVR")
for row in it do
  local g = ezr.round(guess(row), 1)
  out[#out+1] = tostring(g)
  print(("%4d %9s"):format(#out - 1, tostring(g)))
end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
