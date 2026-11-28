-- step1.lua: "Find me unusually good young players"
-- Rank every player by distance to heaven (high OVR+, low Age-),
-- explain what makes them good with a small tree, and also check
-- how far each pick sits above other players of the same age.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local t = ezr.Tbl(ezr.csv(FILE))

-- row number (0-based, data rows only) for every row
local id = {}
for j, r in ipairs(t.rows) do id[r] = j - 1 end

local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

-- how much better than players of the same age? (z-score per age)
local byAge = {}
for _, r in ipairs(t.rows) do
  local a = r[age.at]
  byAge[a] = byAge[a] or ezr.Num()
  byAge[a]:add(r[ovr.at]) end
local function zAge(r)
  local n = byAge[r[age.at]]
  return (r[ovr.at] - n.mu) / (n:div() + 1e-32) end

-- main ranking: distance to heaven over both goals (0 = best)
local Y = t:Y()
local ranked = ezr.keysort(t.rows, Y)

print(("players: %d   mean OVR %.1f   mean Age %.1f"):format(
  #t.rows, ovr.mu, age.mu))
print("")
print("What separates good+young players (tree on d2h):")
ezr.Tree(t, t.rows):show(t)
print("")

print("Top 10 unusually good young players (best first):")
print(("%4s %5s %5s %5s %6s %7s"):format(
  "rank", "row", "OVR", "Age", "d2h", "zAge"))
local picks = {}
for k = 1, 10 do
  local r = ranked[k]
  picks[#picks + 1] = id[r]
  print(("%4d %5d %5d %5d %6.3f %7.2f"):format(
    k, id[r], r[ovr.at], r[age.at], Y(r), zAge(r))) end

print("")
print("Rank 10 cutoff vs median player d2h: " ..
  ("%.3f vs %.3f"):format(Y(ranked[10]), Y(ranked[floor and 1 or math.floor(#ranked/2)+1])))

local parts = {}
for _, p in ipairs(picks) do parts[#parts + 1] = tostring(p) end
print('{"picks": [' .. table.concat(parts, ", ") .. ']}')
