-- step2.lua: "Guess a player's overall rating from his stats"
-- Label a random spread of players, then guess OVR+ for each new player as
-- the average of two ezr-based guesses:
--   (a) the leaf mean of an ezr regression tree grown on the labelled OVR+ values
--   (b) the distance-weighted mean OVR+ of the 3 nearest labelled players (ezr distx)
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, K = 50, 3

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local ovr
for _, c in ipairs(t.cols.y) do if c.name == "OVR+" then ovr = c.at end end

-- 1. label: a random spread of players (representative, not just the best ones)
local lab = ezr.some(t.rows, BUDGET)
for _, r in ipairs(lab) do t:disty(r) end      -- buys the goals of each row

-- 2. learn: an ezr tree that predicts OVR+ directly
local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(t, lab, Y)

-- 3. guess each new player
local function knn(row)
  local near = ezr.slice(ezr.keysort(lab, function(r) return t:distx(row, r) end), 1, K)
  local num, den = 0, 0
  for _, r in ipairs(near) do
    local w = 1 / (t:distx(row, r) + 1e-6)
    num, den = num + w * r[ovr], den + w
  end
  return num / den
end

local src, out = ezr.csv("../../../data/guess_reports.csv"), {}
src()                                            -- skip header
print(("labels spent: %d"):format(oracle.spent()))
print(("%4s %7s %7s %7s"):format("row", "tree", "knn", "guess"))
local j = 0
for row in src do
  local a, b = tree:leaf(t, row), knn(row)
  local g = ezr.round((a + b) / 2, 1)
  print(("%4d %7.1f %7.1f %7s"):format(j, a, b, tostring(g)))
  out[#out + 1] = tostring(g)
  j = j + 1
end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
