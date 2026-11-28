-- step1.lua: "Find me unusually good young players"
-- Score every player by distance to heaven over the goals
-- (OVR+ maximized, Age- minimized) using ezr's disty, then
-- report the 10 players closest to heaven: high rating AND young.
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"

local tbl = ezr.Tbl(ezr.csv(FILE))

-- remember original row numbers (0-based data rows)
local index = {}
for j, r in ipairs(tbl.rows) do index[r] = j - 1 end

-- find goal columns by name
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

-- rank everyone by disty (0 = best: top rating, youngest)
local Y      = tbl:Y()
local ranked = ezr.keysort(tbl.rows, Y)
local win    = tbl:wins()

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div(), age.mu, age:div()))
print("")
print(("%4s %6s %5s %5s %7s %6s"):format(
  "rank", "row", "OVR", "Age", "d2h", "wins"))

local picks = {}
for k = 1, 10 do
  local r = ranked[k]
  picks[#picks + 1] = index[r]
  print(("%4d %6d %5s %5s %7.3f %6.1f"):format(
    k, index[r], ezr.show(r[ovr.at]), ezr.show(r[age.at]),
    Y(r), win(r)))
end

print("")
print("Note: d2h = distance to heaven (0 best) over OVR+ and Age-;")
print("      wins = % of gap from median player to best player closed.")

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
