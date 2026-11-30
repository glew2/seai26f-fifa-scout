-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Label a random sample of low-skill-move players (1-2 stars) and
-- high-skill-move players (4-5 stars). Compare their OVR+ with ezr's stats
-- (cohen + cliffs + ks via ezr.same). Verdict "yes" if the high group rates
-- higher and the gap is not noise.
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET = 50

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local sm
for j, n in ipairs(t.cols.names) do if n == "Skill moves" then sm = j end end

-- 1. split players by the free "Skill moves" column (0-based row ids)
local lowIds, highIds = {}, {}
for j, r in ipairs(t.rows) do
  if r[sm] <= 2 then ezr.push(lowIds, j - 1)
  elseif r[sm] >= 4 then ezr.push(highIds, j - 1) end
end

-- 2. label a random sample from each group, sharing the budget
local nlow  = math.min(math.floor(BUDGET / 2), #lowIds)
local nhigh = math.min(BUDGET - nlow, #highIds)
local function ovrs(ids, k)
  local out = {}
  for _, i in ipairs(ezr.some(ids, k)) do
    ezr.push(out, oracle.label(i)["OVR+"]) end
  return ezr.sorted(out)
end
local lo, hi = ovrs(lowIds, nlow), ovrs(highIds, nhigh)

-- 3. compare with ezr's statistics
local mlo, mhi = ezr.adds(lo), ezr.adds(hi)
local med = function(x) return x[math.floor(#x / 2) + 1] end
local same = ezr.same(lo, hi)

print(("labels spent: %d"):format(oracle.spent()))
print(("%-14s %5s %7s %7s %7s"):format("group", "n", "mean", "median", "sd"))
print(("%-14s %5d %7.2f %7s %7.2f"):format("skill 1-2", #lo, mlo.mu,
  ezr.show(med(lo)), mlo:div()))
print(("%-14s %5d %7.2f %7s %7.2f"):format("skill 4-5", #hi, mhi.mu,
  ezr.show(med(hi)), mhi:div()))
print(("cohen d = %.3f   cliffs delta = %.3f   ks = %.3f"):format(
  ezr.cohen(lo, hi), ezr.cliffs(lo, hi), ezr.ks(lo, hi)))
print("statistically same? " .. tostring(same))

local verdict = (mhi.mu > mlo.mu and not same) and "yes" or "no"
print('{"verdict": "' .. verdict .. '"}')
