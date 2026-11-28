-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- The earlier steps are scripts, not modules. Requiring them would run them and
-- spend the label budget, so this file repeats their ezr calls instead.
-- 1. Label 50 random players, as step2 and step5 do.
-- 2. For each free column, use ezr's discretizer (TBL:cuts with least) to find
--    the cut that best splits OVR+, as step5 does. Keep only the columns where
--    players above the cut rate higher. The gain of a column is the rise in
--    mean OVR+ from crossing that cut.
-- 3. For each youngster, score each column as gain * (1 - his normalized value).
--    A stat he is already strong in has little room to grow. The advice is the
--    column with the highest score.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end

-- 1. label a random sample of 50 players (as step2, step5)
local lab = ezr.some(tbl.rows, 50)
for _, r in ipairs(lab) do tbl:label(r) end
print(("Labels spent: %d"):format(oracle.spent()))

-- 2. best OVR+ cut per column (as step5)
local Y = function(r) return r[ovr] end
local levers = {}
for _, c in ipairs(tbl.cols.x) do
  local b = ezr.least()
  tbl:cuts(lab, c, Y, ezr.Num, b)
  b = b()
  if b then
    local yes, no = tbl:divide(lab, c, b[3])
    local lo, hi = ezr.adds(ezr.map(yes, Y)), ezr.adds(ezr.map(no, Y))
    if lo.mu < hi.mu then
      levers[#levers+1] = {c=c, cut=b[3], gain=hi.mu - lo.mu} end end end
print(("%d columns where a higher stat goes with a higher OVR+"):format(#levers))

-- 3. advice per youngster
local ids = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
print("\n row  advice                 now   cut  gainOVR")
local out = {}
for _, id in ipairs(ids) do
  local row = tbl.rows[id + 1]
  local best = ezr.least()
  for _, l in ipairs(levers) do
    local x = row[l.c.at]
    if x ~= "?" then best{-l.gain * (1 - l.c:norm(x)), l} end end
  local l = best()[2]
  print(("%4d  %-20s %5s %5s %8.2f"):format(
    id, l.c.name, ezr.show(row[l.c.at]), ezr.show(l.cut), l.gain))
  out[#out+1] = ('"%d": "%s"'):format(id, l.c.name) end
print('{"advice": {' .. table.concat(out, ", ") .. '}}')
