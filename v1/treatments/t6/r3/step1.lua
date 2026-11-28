-- step1.lua: "Find me unusually good young players"
-- Rank every player by distance to heaven over the goals
-- (OVR+ maximized, Age- minimized), then report the best 10.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

-- row object -> row number (0-based, data rows only)
local id = {}
for i, r in ipairs(tbl.rows) do id[r] = i - 1 end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end end

local best = ezr.slice(ezr.keysort(tbl.rows, tbl:Y()), 1, 10)

print(("%-5s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
local picks = {}
for _, r in ipairs(best) do
  picks[#picks + 1] = id[r]
  print(("%-5d %5s %5s %6.3f"):format(
    id[r], ezr.show(r[ovr]), ezr.show(r[age]), tbl:disty(r))) end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
