-- step5.lua: "Why are the low-rated players low-rated?"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So, like step2/step3, this file calls ezr directly.
-- Buy OVR+ for 50 random players. For each free column, use ezr's own
-- discretizer (TBL:cuts with a `least` reducer) to find the single cut
-- that best separates high from low OVR+. Keep only columns whose low
-- side has the lower rating, i.e. a low value goes with a low rating.
-- Rank those columns by how well their cut explains OVR+.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local BUDGET = 50

-- 1. label a random spread of players (as in step2)
local ids = {}
for j = 1, #tbl.rows do ids[j] = j end
local lab, ovr = {}, {}
for _, j in ipairs(ezr.some(ids, BUDGET)) do
  local r = tbl.rows[j]
  ovr[r] = oracle.label(j - 1)["OVR+"]
  lab[#lab+1] = r end
local Y   = function(r) return ovr[r] end
local all = ezr.adds(ezr.map(lab, Y))

-- 2. best cut per column on OVR+, via ezr's discretizer
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local best = ezr.least()
  tbl:cuts(lab, c, Y, ezr.Num, best)
  local b = best()
  if b then
    local yes, no = tbl:divide(lab, c, b[3])
    local lo = ezr.adds(ezr.map(yes, Y))
    local hi = ezr.adds(ezr.map(no, Y))
    if lo.mu < hi.mu then
      blame[#blame+1] = {c = c, val = b[1], v = b[3], lo = lo, hi = hi} end end end
blame = ezr.keysort(blame, function(b) return b.val end)

-- 3. report
print(("labels spent: %d"):format(oracle.spent()))
print(("mean OVR+ of labelled players: %.2f (sd %.2f)"):format(all.mu, all:div()))
print("rank  column               cut      n  OVR+ low side  n  OVR+ high side  spread")
for k = 1, math.min(10, #blame) do
  local b = blame[k]
  print(("%4d  %-18s <= %-6s %3d  %8.2f      %3d  %8.2f        %.2f"):format(
        k, b.c.name, tostring(ezr.round(b.v)), b.lo.n, b.lo.mu,
        b.hi.n, b.hi.mu, b.val)) end

local names = {}
for k = 1, math.min(3, #blame) do
  names[k] = '"' .. blame[k].c.name .. '"' end
print("Low-rated players are mostly those with low " ..
      table.concat(ezr.map(ezr.slice(blame, 1, 3),
        function(b) return b.c.name end), ", ") .. ".")
print('{"stats": [' .. table.concat(names, ", ") .. ']}')
