-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- Earlier steps are scripts, not modules: requiring them would rerun them and
-- spend their budget. So this reuses step2's recipe (a random spread of 50 labels,
-- ezr's Tree grown on OVR+ alone) and step5's per-column cuts (ezr's cuts + least).
-- For each youngster, every free stat is raised by one standard deviation (capped
-- at the best value seen) and the tree re-guesses his OVR+. The stat with the
-- biggest predicted gain wins. Ties (stats the tree never splits on) are broken by
-- step5's cuts: the gain from crossing that column's best split, if the raise crosses it.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end

local lab = ezr.some(tbl.rows, 50)            -- step2: a random spread
for _, r in ipairs(lab) do tbl:label(r) end
local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(tbl, lab, Y)
tree:show(tbl)

-- step5: best cut per column, plus the OVR+ jump from its low side to its high side
local cut, top = {}, {}
for _, c in ipairs(tbl.cols.x) do
  local b = ezr.least(); tbl:cuts(lab, c, Y, ezr.Num, b); local w = b()
  if w then
    local yes, no = tbl:divide(lab, c, w[3])
    cut[c.at] = {v=w[3], jump=ezr.adds(ezr.map(no, Y)).mu - ezr.adds(ezr.map(yes, Y)).mu} end
  top[c.at] = -math.huge
  for _, r in ipairs(tbl.rows) do
    if r[c.at] ~= "?" then top[c.at] = math.max(top[c.at], r[c.at]) end end end

local who = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
print(("\nlabels spent: %d"):format(oracle.spent()))
print(" row  OVR(guess)  work on               from    to   OVR gain")
local out = {}
for _, i in ipairs(who) do
  local r, best = tbl.rows[i + 1], nil
  local base = tree:leaf(tbl, r)
  for _, c in ipairs(tbl.cols.x) do
    local v = r[c.at]
    if v ~= "?" and v < top[c.at] then
      local new = ezr.copy(r)
      new[c.at] = math.min(v + c:div(), top[c.at])
      local g   = tree:leaf(tbl, new) - base
      local k   = cut[c.at]
      local tie = (k and v <= k.v and new[c.at] > k.v) and k.jump or 0
      if not best or g > best.g or (g == best.g and tie > best.tie) then
        best = {g=g, tie=tie, name=c.name, from=v, to=new[c.at]} end end end
  print(("%4d %11.1f  %-20s %5s %5s %+9.1f"):format(i, base, best.name,
        tostring(ezr.round(best.from)), tostring(ezr.round(best.to)), best.g))
  out[#out + 1] = ('"%d": "%s"'):format(i, best.name) end
print("(each stat raised by one standard deviation, capped at the best seen)")
print('{"advice": {' .. table.concat(out, ", ") .. '}}')
