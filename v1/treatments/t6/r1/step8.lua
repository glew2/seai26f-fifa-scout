-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- Earlier steps are scripts, not modules, so requiring them would rerun them.
-- This step reuses step2's model: an ezr regression tree (maxd=8, leaf=4)
-- that predicts OVR+ from the stats.
-- For each youngster, raise each stat in turn by one standard deviation of
-- that stat. The raise is capped at the best value seen in the data. The
-- stat whose raise lifts his predicted OVR+ the most is the advice. On a
-- tie, the earlier column in the file wins.
local ezr = require"ezr"

ezr.the.maxd, ezr.the.leaf = 8, 4      -- same tree settings as step2

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
local Y   = function(r) return r[ovr.at] end
local t   = ezr.Tree(tbl, tbl.rows, Y)

-- best value seen for each stat (the cap on any raise)
local top = {}
for _, c in ipairs(tbl.cols.x) do
  top[c.at] = -math.huge
  for _, r in ipairs(tbl.rows) do
    if r[c.at] ~= "?" then top[c.at] = math.max(top[c.at], r[c.at]) end end end

local YOUNG = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

print(("%5s %5s %5s %6s  %-20s %6s %6s %6s"):format(
      "row", ovr.name, age.name, "pred", "work on", "from", "to", "gain"))
local parts = {}
for _, k in ipairs(YOUNG) do
  local r    = tbl.rows[k + 1]
  local base = t:leaf(tbl, r)
  local best
  for _, c in ipairs(tbl.cols.x) do
    if r[c.at] ~= "?" then
      local s = ezr.copy(r)
      s[c.at] = math.min(top[c.at], r[c.at] + c:div())
      local gain = t:leaf(tbl, s) - base
      if not best or gain > best.gain then
        best = {gain=gain, col=c, to=s[c.at]} end end end
  print(("%5d %5s %5s %6.1f  %-20s %6s %6s %6.2f"):format(k,
        ezr.show(r[ovr.at]), ezr.show(r[age.at]), base, best.col.name,
        ezr.show(r[best.col.at]), ezr.show(best.to), best.gain))
  parts[#parts+1] = ('"%d": "%s"'):format(k, best.col.name)
end

print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
