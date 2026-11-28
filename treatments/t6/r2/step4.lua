-- step4.lua: "As new scouting reports arrive one at a time, tell me
-- right away if each player is worth a closer look"
-- Score each report with ezr's distance-to-heaven (disty, as in
-- step1), using column stats from fifa1000.csv plus the reports
-- seen so far. Flag a report if it lands in the best 10% of all
-- players known so far. After deciding, fold the report in.
local ezr = require"ezr"

local tbl  = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local Y    = tbl:Y()
local TOP  = 0.10                      -- "closer look" = best 10%

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c else age = c end end

-- d2h score that separates the best TOP fraction of known players
local function cutoff(    ds)
  ds = ezr.sorted(ezr.map(tbl.rows, Y))
  return ds[math.max(1, math.floor(TOP * #ds))] end

local src, flagged, n = ezr.csv("../../../data/stream_reports.csv"), {}, 0
src()                                   -- skip header
print(("%4s %5s %4s %6s %6s %s"):format(
  "row", "OVR", "Age", "d2h", "cut", "flag"))
for r in src do
  local cut, d = cutoff(), Y(r)         -- decide on what is known now
  local hit = d <= cut
  if hit then ezr.push(flagged, n) end
  if hit or n < 10 then
    print(("%4d %5s %4s %6.3f %6.3f %s"):format(
      n, ezr.show(r[ovr.at]), ezr.show(r[age.at]), d, cut,
      hit and "LOOK" or "")) end
  tbl:add(r)                            -- now it is history
  n = n + 1
end
print(("Reports: %d   flagged: %d"):format(n, #flagged))

print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
