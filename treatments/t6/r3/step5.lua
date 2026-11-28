-- step5.lua: "Why are the low-rated players low-rated?"
-- Earlier steps are scripts, not modules: requiring them would run them and
-- spend the budget. So, as step2 does, label 50 random players (a spread-out
-- sample suits explanation better than a search for the best). Then use ezr's
-- own discretizer (TBL:cuts, least) with OVR+ as the only target: for each free
-- column, find the cut that best splits OVR+. A column is "to blame" when
-- players below its cut have lower OVR+. Columns are ranked by how cleanly
-- their cut separates OVR+ (lower weighted sd = cleaner). A tree over the same
-- target (ezr.Tree, as in step1/step4) shows the story.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end

-- 1. label a random sample of 50 players (as step2)
local lab = ezr.some(tbl.rows, 50)
for _, r in ipairs(lab) do tbl:label(r) end
print(("Labels spent: %d"):format(oracle.spent()))

-- 2. tree whose leaves are mean OVR+ (lowest-rated leaf marked first)
local Y = function(r) return r[ovr] end
print("\nTree of OVR+ (leaf value = mean OVR+):")
ezr.Tree(tbl, lab, Y):show(tbl)

-- 3. best OVR+ cut per column; keep those where low stat -> low OVR+
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local b = ezr.least()
  tbl:cuts(lab, c, Y, ezr.Num, b)
  b = b()
  if b then
    local yes, no = tbl:divide(lab, c, b[3])
    local lo, hi = ezr.adds(ezr.map(yes, Y)), ezr.adds(ezr.map(no, Y))
    if lo.mu < hi.mu then
      blame[#blame+1] = {val=b[1], name=c.name, cut=b[3], lo=lo, hi=hi} end end end
blame = ezr.keysort(blame, function(t) return t.val end)

print("\nrank  column                 cut   n<=  OVR<=   n>   OVR>   spread")
local names = {}
for k, t in ipairs(blame) do
  if k <= 10 then
    print(("%4d  %-20s %5s %5d %6.1f %4d %6.1f %8.2f"):format(
      k, t.name, ezr.show(t.cut), t.lo.n, t.lo.mu, t.hi.n, t.hi.mu, t.val)) end
  if k <= 3 then names[k] = '"' .. t.name .. '"' end end

print("\nLow-rated players are mostly those low on: " ..
      table.concat(ezr.map(ezr.slice(blame, 1, 3), "name"), ", "))
print('{"stats": [' .. table.concat(names, ", ") .. ']}')
