-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Earlier steps are scripts, not modules: requiring them would rerun them and
-- spend their budget. So this reuses step1's recipe, with fewer labels so the
-- same 50-label budget also pays for a random baseline:
--   method: acquirer labels 25, Tree ranks the rest, label its top 10,
--           and pick the best 10 of those 35 (as step1 does);
--   random: label 15 players picked at random.
-- Then step3's stats (ezr.same, cliffs, cohen) compare d2h of the method's
-- picks against the random players (d2h: 0 = best, high OVR+ and young).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

-- method (step1, with a smaller budget)
local lab = tbl:acquirer(25)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local tree = ezr.Tree(tbl, lab)
tree:show(tbl)
local rest = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
for _, r in ipairs(ezr.slice(ezr.keysort(rest,
                   function(r) return tree:leaf(tbl, r) end), 1, 10)) do
  lab[#lab+1] = r end

-- random baseline: whatever is left of the budget
local rnd = ezr.some(tbl.rows, 50 - oracle.spent())
for _, r in ipairs(rnd) do tbl:disty(r) end

-- score everything only after all labels are in (same normalisation for all)
local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local M = ezr.sorted(ezr.map(best, tbl:Y()))
local R = ezr.sorted(ezr.map(rnd,  tbl:Y()))
local med = function(t) return t[math.floor(#t/2)+1] end
local same = ezr.same(M, R)

local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end end
local function means(rows)
  return ezr.adds(ezr.map(rows, function(r) return r[ovr] end)).mu,
         ezr.adds(ezr.map(rows, function(r) return r[age] end)).mu end
local mo, ma = means(best)
local ro, ra = means(rnd)

print(("\nlabels spent: %d"):format(oracle.spent()))
print("            n  median d2h  mean OVR+  mean Age-")
print(("method %6d %11.2f %10.1f %10.1f"):format(#M, med(M), mo, ma))
print(("random %6d %11.2f %10.1f %10.1f"):format(#R, med(R), ro, ra))
print(("cohen %s  cliffs %s  statistically same? %s"):format(
  tostring(ezr.round(ezr.cohen(M, R))), tostring(ezr.round(ezr.cliffs(M, R))),
  tostring(same)))

local picks = {}
for k, r in ipairs(best) do picks[k] = idx[r] end
local verdict = (med(M) < med(R) and not same) and "yes" or "no"
print('{"verdict": "' .. verdict .. '", "picks": [' ..
      table.concat(picks, ", ") .. ']}')
