-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So, like step1, this file calls ezr directly.
-- Method (step1's, smaller): 30 labels on ezr's active learner, a tree on
-- them, buy the tree's top 10 guesses, and pick the 10 best labelled.
-- Baseline: 10 players picked at random (10 more labels). Total <= 50.
-- Compare the two groups' distance-to-heaven (d2h: high OVR+, low Age-)
-- with ezr's stats tests (same = cohen + cliffs + ks).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ACQ, CHECK, RAND = 30, 10, 10

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

-- 1. our method (as in step1)
local lab  = tbl:acquirer(ACQ)
local tree = ezr.Tree(tbl, lab)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local rest = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
rest = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)
for j = 1, math.min(CHECK, #rest) do
  tbl:disty(rest[j]); lab[#lab+1] = rest[j] end

-- 2. random baseline
local rnd = ezr.some(tbl.rows, RAND)
for _, r in ipairs(rnd) do tbl:disty(r) end

-- 3. score both with the final (shared) normalization
local picks = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local function report(name, rows)
  local d = ezr.sorted(ezr.map(rows, tbl:Y()))
  local o = ezr.adds(ezr.map(rows, ovr))
  local a = ezr.adds(ezr.map(rows, age))
  print(("%-8s %3d   %8.2f   %8.2f   %7.3f   %7.3f"):format(
        name, #rows, o.mu, a.mu, ezr.adds(d).mu, d[math.floor(#d/2)+1]))
  return d end

print(("labels spent: %d"):format(oracle.spent()))
print("group      n   mean OVR+  mean Age-  mean d2h  median d2h")
local dm = report("method", picks)
local dr = report("random", rnd)
local better = dm[math.floor(#dm/2)+1] < dr[math.floor(#dr/2)+1]
local differ = not ezr.same(dm, dr)
print(("cohen d %.3f  cliffs delta %.3f  significantly different: %s"):format(
      ezr.cohen(dm, dr), ezr.cliffs(dm, dr), tostring(differ)))
local yes = better and differ
print(yes and "Answer: yes, our method picks better players than random."
           or "Answer: no clear evidence our method beats random picks.")
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
      table.concat(ezr.map(picks, function(r) return idx[r] end), ", ") .. ']}')
