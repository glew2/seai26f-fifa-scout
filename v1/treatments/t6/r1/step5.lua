-- step5.lua: "Why are the low-rated players low-rated?"
-- For every stat (x column), ask ezr's discretizer for its best single
-- cut on OVR+ (the cut that most reduces OVR+ spread). The stats whose
-- best cut purifies OVR+ the most are the ones most to blame: below the
-- cut, players are rated low. Reuses Tbl, csv, cuts, least, divide, adds.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr = tbl.cols.y[1]
local Y   = function(r) return r[ovr.at] end

local scores = {}
for _, c in ipairs(tbl.cols.x) do
  local best = ezr.least()
  tbl:cuts(tbl.rows, c, Y, ezr.Num, best)
  local b = best()
  if b then ezr.push(scores, {val=b[1], col=c, cut=b[3]}) end end
scores = ezr.keysort(scores, function(s) return s.val end)

print(("%-20s %6s %6s %8s %6s %8s %6s"):format(
      "stat", "spread", "cut", "lowOVR", "nLow", "highOVR", "nHigh"))
for j = 1, math.min(10, #scores) do
  local s = scores[j]
  local yes, no = tbl:divide(tbl.rows, s.col, s.cut)
  print(("%-20s %6.2f %6s %8.2f %6d %8.2f %6d"):format(
        s.col.name, s.val, ezr.show(s.cut),
        ezr.adds(ezr.map(yes, Y)).mu, #yes,
        ezr.adds(ezr.map(no, Y)).mu, #no)) end
print(("(sd of OVR+ overall = %.2f; lower spread = stat explains more)")
      :format(ovr:div()))

local names = {}
for j = 1, math.min(3, #scores) do
  names[j] = '"' .. scores[j].col.name .. '"' end
print('{"stats": [' .. table.concat(names, ", ") .. ']}')
