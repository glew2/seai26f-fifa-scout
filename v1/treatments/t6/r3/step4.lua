-- step4.lua: "As new scouting reports come in one at a time, tell me
-- right away if each player is worth a closer look"
-- Same idea as step1: rank by distance to heaven over the goals
-- (OVR+ maximized, Age- minimized). Each report is judged on arrival
-- against everything seen so far (fifa1000 + earlier reports). It is
-- flagged if it lands in the best 10% of that pool. Then it joins the
-- pool, so later judgements also use it.
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

local TOP = 0.10  -- flag reports in the best 10% so far

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end end

-- d2h that a row must beat to be in the best TOP fraction of the pool
local function cutoff()
  local ds = ezr.sorted(ezr.map(tbl.rows, tbl:Y()))
  return ds[math.max(1, math.floor(TOP * #ds))] end

local flagged, src, first, n = {}, ezr.csv("../../../data/stream_reports.csv"), true, 0
print(("%-5s %5s %5s %6s %6s %s"):format("row", "OVR", "Age", "d2h", "cut", "flag"))
for r in src do
  if first then first = false else
    local d, cut = tbl:disty(r), cutoff()
    local hit = d <= cut
    if hit then
      flagged[#flagged + 1] = n
      print(("%-5d %5s %5s %6.3f %6.3f %s"):format(
        n, ezr.show(r[ovr]), ezr.show(r[age]), d, cut, "*")) end
    tbl:add(r)        -- this report now informs later decisions
    n = n + 1 end end

print(("%d reports read, %d flagged"):format(n, #flagged))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
