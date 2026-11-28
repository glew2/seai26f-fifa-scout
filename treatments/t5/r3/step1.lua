-- step1.lua: "Find me unusually good young players"
-- Rank every player by distance to heaven (d2h) over the two goal
-- columns: OVR+ (maximize) and Age- (minimize). The 10 rows with the
-- smallest d2h are the best mix of high rating and youth.

local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"

-- load the data, remembering each row's 0-based row number
local rowid = {}
local src, n = ezr.csv(FILE), -1
local tbl = ezr.Tbl(function()
  local r = src()
  if r then
    if n >= 0 then rowid[r] = n end
    n = n + 1 end
  return r end)

-- find the goal columns by name
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

print(("players: %d"):format(#tbl.rows))
print(("OVR  mean %.1f  sd %.1f"):format(ovr:mid(), ovr:div()))
print(("Age  mean %.1f  sd %.1f"):format(age:mid(), age:div()))
print("")

-- sort by distance to heaven: 0 = best (high OVR, young)
local ranked = ezr.keysort(tbl.rows, tbl:Y())

local function z(c, v) return (v - c:mid()) / (c:div() + 1e-32) end

print(("%4s %6s %5s %5s %8s %8s"):format(
  "rank", "row", "OVR", "Age", "OVR(z)", "d2h"))
local picks = {}
for k = 1, 10 do
  local r = ranked[k]
  picks[#picks + 1] = rowid[r]
  print(("%4d %6d %5d %5d %8.2f %8.3f"):format(
    k, rowid[r], r[ovr.at], r[age.at], z(ovr, r[ovr.at]),
    tbl:disty(r)))
end

print("")
print("These players combine ratings well above the pool mean with")
print("ages well below it: the strongest (OVR, youth) trade-offs.")

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
