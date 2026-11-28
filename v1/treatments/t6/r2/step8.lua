-- step8.lua: "Which one stat should this youngster work on to raise
-- his rating the most?"
-- Learn step2's regression tree (ezr's Tree, OVR+ as target). For each
-- youngster, raise one stat (x column) at a time by one standard
-- deviation, capped at the best value seen in the data, and walk the
-- improved player down the tree. The stat whose boost gives the biggest
-- predicted OVR gain is the advice.
-- (Earlier steps are scripts, not modules, so only ezr is required.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local KIDS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c else age = c end end

ezr.the.maxd = 8                          -- as in step2
local Y    = function(r) return r[ovr.at] end
local tree = ezr.Tree(tbl, tbl.rows, Y)

-- best value seen per x column (the cap for any boost)
local top = {}
for _, c in ipairs(tbl.cols.x) do
  top[c.at] = -math.huge
  for _, r in ipairs(tbl.rows) do top[c.at] = math.max(top[c.at], r[c.at]) end end

print(("%5s %4s %4s %6s  %-20s %6s %6s"):format(
  "row", "OVR", "Age", "guess", "work on", "from", "gain"))
local advice = {}
for _, k in ipairs(KIDS) do
  local r    = tbl.rows[k + 1]
  local base = tree:leaf(tbl, r)
  local best
  for _, c in ipairs(tbl.cols.x) do
    local v = r[c.at]
    local up = math.min(top[c.at], v + c:div())
    if up > v then
      local r2 = ezr.copy(r)
      r2[c.at] = up
      local gain = tree:leaf(tbl, r2) - base
      if not best or gain > best.gain then
        best = {name = c.name, gain = gain, from = v, to = up} end end end
  advice[#advice + 1] = ('"%d": "%s"'):format(k, best.name)
  print(("%5d %4s %4s %6.1f  %-20s %6s %6.2f"):format(
    k, ezr.show(r[ovr.at]), ezr.show(r[age.at]), base,
    best.name, ezr.show(best.from), best.gain))
end

print('{"advice": {' .. table.concat(advice, ", ") .. '}}')
