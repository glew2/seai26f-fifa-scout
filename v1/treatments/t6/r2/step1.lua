-- step1.lua: "Find me unusually good young players"
-- Rank every player by ezr's distance-to-heaven (disty), which
-- already folds both goals (OVR+ high, Age- low) into one score.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local id = {}                       -- row ref -> 0-based row number
for j, r in ipairs(tbl.rows) do id[r] = j - 1 end

local Y    = tbl:Y()
local best = ezr.slice(ezr.keysort(tbl.rows, Y), 1, 10)

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c else age = c end end

print(("Players: %d   mean OVR %.1f   mean Age %.1f"):format(
  #tbl.rows, ovr:mid(), age:mid()))
print(("%4s %6s %5s %4s %6s"):format("rank","row","OVR","Age","d2h"))
local picks = {}
for k, r in ipairs(best) do
  picks[k] = id[r]
  print(("%4d %6d %5s %4s %6.3f"):format(
    k, id[r], ezr.show(r[ovr.at]), ezr.show(r[age.at]), Y(r)))
end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
