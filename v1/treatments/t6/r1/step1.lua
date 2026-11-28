-- step1.lua: "Find me unusually good young players"
-- Rank every player by distance to heaven (high OVR+, low Age-)
-- using ezr's disty, then report the 10 closest.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

local best = ezr.slice(ezr.keysort(tbl.rows, tbl:Y()), 1, 10)

local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
print(("%5s %5s %5s %6s"):format("row", ovr.name, age.name, "d2h"))
local picks = {}
for _, r in ipairs(best) do
  picks[#picks+1] = idx[r]
  print(("%5d %5s %5s %6.3f"):format(idx[r], ezr.show(r[ovr.at]),
        ezr.show(r[age.at]), tbl:disty(r)))
end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
