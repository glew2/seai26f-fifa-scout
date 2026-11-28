-- step4.lua: "As reports stream in, flag players worth a closer look"
-- Earlier steps are scripts, not modules, so requiring them would rerun them.
-- This step reuses the same ezr calls they use: Tbl, csv, disty and keysort.
-- Each report joins the table as it arrives, so the column stats see only
-- fifa1000.csv plus the reports read so far. A report is flagged when its
-- distance to heaven (high OVR+, low Age-) is in the best 10% of all
-- players seen so far, itself included.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
local TOP = 0.10

local src, flagged, j = ezr.csv("../../../data/stream_reports.csv"), {}, -1
src() -- skip header
print(("%5s %5s %5s %6s %6s %5s"):format("row", ovr.name, age.name, "d2h", "cut", "flag"))
for r in src do
  j = j + 1
  tbl:add(r)                                   -- learn from what has arrived
  local ys  = ezr.sorted(ezr.map(tbl.rows, tbl:Y()))
  local cut = ys[math.max(1, math.floor(TOP * #ys))]
  local d   = tbl:disty(r)
  local hit = d <= cut
  if hit then flagged[#flagged+1] = j end
  if hit or j < 10 then
    print(("%5d %5s %5s %6.3f %6.3f %5s"):format(j, ezr.show(r[ovr.at]),
          ezr.show(r[age.at]), d, cut, hit and "YES" or "-")) end
end
print(("%d of %d reports flagged"):format(#flagged, j + 1))

print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
