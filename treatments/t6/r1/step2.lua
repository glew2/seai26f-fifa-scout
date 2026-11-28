-- step2.lua: "Guess a player's overall rating from his stats"
-- Buy OVR+ for 50 players spread across the free columns, grow an
-- ezr Tree on OVR+, then guess each new report as the mean of its
-- tree-leaf guess and its 3 nearest labelled neighbours (ezr distx).
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
local ovr
for _, c in ipairs(tbl.cols.y) do if c.name == "OVR+" then ovr = c.at end end

-- label a random, spread-out sample of 50 players
local ids = {}
for j = 0, #tbl.rows - 1 do ids[#ids+1] = j end
local lab = {}
for _, j in ipairs(ezr.some(ids, ezr.the.budget)) do
  local r, y = tbl.rows[j+1], oracle.label(j)
  for _, c in ipairs(tbl.cols.y) do r[c.at] = y[c.name] end
  lab[#lab+1] = r end

local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(tbl, lab, Y)

local function guess(r)
  local near, s = ezr.keysort(lab, function(z) return tbl:distx(r, z) end), 0
  for k = 1, 3 do s = s + near[k][ovr] end
  return (tree:leaf(tbl, r) + s / 3) / 2 end

-- demo: in-sample error on the labelled players
local err = ezr.adds(ezr.map(lab, function(r)
  return math.abs(tree:leaf(tbl, r) - r[ovr]) end))
print("Labelled players: " .. oracle.spent())
print(("Tree mean abs error on its own labels: %.2f"):format(err.mu))

local out, first = {}, true
for r in ezr.csv("../../../data/guess_reports.csv") do
  if first then first = false
  else out[#out+1] = ezr.round(guess(r), 1) end end

print("\nFirst 10 guesses of OVR+:")
for j = 1, math.min(10, #out) do print(("%4d %6.1f"):format(j-1, out[j])) end
print('{"guesses": [' .. table.concat(ezr.map(out, tostring), ", ") .. ']}')
