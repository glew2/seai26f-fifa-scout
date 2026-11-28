-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Group OVR+ by Skill moves, rank the groups with ezr's stats
-- (ranks/same = cohen+cliffs+ks), then compare few vs many tricks.
-- (Earlier steps are scripts, not modules, so only ezr is required.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr, sm
for _, c in ipairs(tbl.cols.all) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Skill moves" then sm = c end end

-- OVR lists per skill-moves level
local groups, low, high = {}, {}, {}
for _, r in ipairs(tbl.rows) do
  local k = "sm" .. ezr.show(r[sm.at])
  groups[k] = groups[k] or {}
  ezr.push(groups[k], r[ovr.at])
  if r[sm.at] <= 2 then ezr.push(low, r[ovr.at]) end
  if r[sm.at] >= 4 then ezr.push(high, r[ovr.at]) end
end

-- rank the levels (big=true: higher OVR is better)
local rk = ezr.ranks(groups, true)
print(("%6s %5s %7s %7s %5s"):format("skill", "n", "meanOVR", "medOVR", "rank"))
for _, k in ipairs(ezr.keys(groups)) do
  local s = ezr.sorted(groups[k])
  print(("%6s %5d %7.1f %7s %5d"):format(
    k, #s, ezr.adds(s):mid(), ezr.show(s[math.floor(#s/2)+1]), rk.ranks[k]))
end

-- few tricks (<=2) vs many tricks (>=4)
low, high = ezr.sorted(low), ezr.sorted(high)
local lo, hi = ezr.adds(low), ezr.adds(high)
local same = ezr.same(low, high)
print(("Skill moves <=2: n=%d mean OVR %.1f"):format(lo.n, lo:mid()))
print(("Skill moves >=4: n=%d mean OVR %.1f"):format(hi.n, hi:mid()))
print(("cohen %.2f  cliffs %.2f  ks %.2f  statistically same? %s"):format(
  ezr.cohen(low, high), ezr.cliffs(low, high), ezr.ks(low, high),
  tostring(same)))

local verdict = (not same and hi:mid() > lo:mid()) and "yes" or "no"
print('{"verdict": "' .. verdict .. '"}')
