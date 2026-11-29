-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So this file reuses ezr's helpers (Tbl, csv, some,
-- shuffle, adds, sorted, same, cohen, cliffs) instead.
-- Buy OVR+ for 50 players spread evenly over the skill-move levels.
-- Compare low-skill vs high-skill ratings with ezr's stats tests.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local BUDGET = 50

local at
for j, s in ipairs(tbl.cols.names) do if s == "Skill moves" then at = j end end

-- 1. stratified labelling: equal share per skill level, then fill randomly
local by = {}
for j, r in ipairs(tbl.rows) do
  local k = r[at]; by[k] = by[k] or {}; table.insert(by[k], j) end
local levels = ezr.sorted(ezr.kap(by, function(k) return k end))
local per = math.floor(BUDGET / #levels)
local seen, lab = {}, {}
local function buy(j)
  if seen[j] or oracle.spent() >= BUDGET then return end
  seen[j] = true
  lab[#lab+1] = {skill = tbl.rows[j][at], ovr = oracle.label(j - 1)["OVR+"]} end
for _, k in ipairs(levels) do
  for _, j in ipairs(ezr.some(by[k], per)) do buy(j) end end
local ids = {}
for j = 1, #tbl.rows do ids[j] = j end
for _, j in ipairs(ezr.shuffle(ids)) do buy(j) end

-- 2. mean OVR+ per level
print(("labels spent: %d"):format(oracle.spent()))
print("skill   n   mean OVR+")
for _, k in ipairs(levels) do
  local o = {}
  for _, p in ipairs(lab) do if p.skill == k then o[#o+1] = p.ovr end end
  local s = ezr.adds(o)
  print(("%5s %3d   %8.2f"):format(tostring(k), s.n, s.mu)) end

-- 3. correlation, and low vs high skill groups
local xs = ezr.adds(ezr.map(lab, function(p) return p.skill end))
local ys = ezr.adds(ezr.map(lab, function(p) return p.ovr end))
local s = 0
for _, p in ipairs(lab) do s = s + (p.skill - xs.mu) * (p.ovr - ys.mu) end
local corr = s / ((#lab - 1) * (xs:div() + 1e-32) * (ys:div() + 1e-32))

local lo, hi = {}, {}
for _, p in ipairs(lab) do
  if p.skill < xs.mu then lo[#lo+1] = p.ovr
  elseif p.skill > xs.mu then hi[#hi+1] = p.ovr end end
lo, hi = ezr.sorted(lo), ezr.sorted(hi)
local loS, hiS = ezr.adds(lo), ezr.adds(hi)
local differ = #lo > 1 and #hi > 1 and not ezr.same(lo, hi)

print(("correlation(skill moves, OVR+): %.3f"):format(corr))
print(("low-skill  (< %.2f): n=%d mean OVR+ %.2f"):format(xs.mu, loS.n, loS.mu))
print(("high-skill (> %.2f): n=%d mean OVR+ %.2f"):format(xs.mu, hiS.n, hiS.mu))
if #lo > 1 and #hi > 1 then
  print(("cohen d %.3f  cliffs delta %.3f  significantly different: %s"):format(
        ezr.cohen(lo, hi), ezr.cliffs(lo, hi), tostring(differ))) end

local yes = differ and hiS.mu > loS.mu and corr > 0
print(yes and "Answer: yes, more skill moves go with higher ratings."
           or "Answer: no clear evidence that more skill moves mean higher ratings.")
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
