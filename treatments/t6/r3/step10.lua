-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Earlier steps are scripts, not modules: requiring them would run them and
-- spend the budget. So this file repeats their ezr calls instead, and splits
-- the 50 labels evenly between two scouts.
-- 1. Method (as step1): 20 labels on ezr's active learner, then a tree on
--    them. The tree ranks the unlabelled rest, and its top 5 get labelled.
--    The method's picks are its best 10 of those 25 players.
-- 2. Random: 25 random players that the method did not label. Its picks are
--    its best 10 of those 25.
-- 3. Compare the two sets of picks by d2h (0 is best: high OVR, low Age).
--    ezr.same runs cohen, cliffs and ks on them. The verdict is "yes" when the
--    picks differ and the method's median d2h is lower.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local rowid = {}
for j, r in ipairs(tbl.rows) do rowid[r] = j - 1 end
local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end end

-- 1. method: active learning plus the tree's top picks (as step1), 25 labels
local lab = tbl:acquirer(20)
local tree, seen = ezr.Tree(tbl, lab), {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(ezr.keysort(tbl.rows, function(r) return tree:leaf(tbl, r) end)) do
  if #lab >= 25 then break end
  if not seen[r] then seen[r] = true; ezr.push(lab, r); tbl:disty(r) end end

-- 2. random scout: 25 unseen players
local rest = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
local rnd = ezr.some(rest, 25)
for _, r in ipairs(rnd) do tbl:label(r) end
print(("Labels spent: %d (25 method, 25 random)"):format(oracle.spent()))

-- 3. each scout's best 10; d2h is computed once every label is in
local mine  = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local yours = ezr.slice(ezr.keysort(rnd, tbl:Y()), 1, 10)
local function report(name, rows)
  local d, o, a = {}, ezr.Num(), ezr.Num()
  print(("\n%s picks:\n   row   OVR   Age   d2h"):format(name))
  for _, r in ipairs(rows) do
    d[#d+1] = tbl:disty(r); o:add(r[ovr]); a:add(r[age])
    print(("%6d %5s %5s %5.2f"):format(rowid[r], ezr.show(r[ovr]),
      ezr.show(r[age]), d[#d])) end
  print(("mean OVR=%.2f mean Age=%.2f"):format(o.mu, a.mu))
  return ezr.sorted(d) end
local dm, dr = report("Method", mine), report("Random", yours)

local mid = function(t) return t[math.floor(#t/2)+1] end
print(("\nmedian d2h: method=%.3f random=%.3f"):format(mid(dm), mid(dr)))
print(("cohen=%.2f cliffs=%.2f ks=%.2f"):format(
  ezr.cohen(dm, dr), ezr.cliffs(dm, dr), ezr.ks(dm, dr)))
local same = ezr.same(dm, dr)
local yes  = (not same) and mid(dm) < mid(dr)
print(("Statistically same? %s. Method beats random? %s"):format(
  tostring(same), yes and "yes" or "no"))

local picks = ezr.map(mine, function(r) return rowid[r] end)
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
      table.concat(picks, ", ") .. ']}')
