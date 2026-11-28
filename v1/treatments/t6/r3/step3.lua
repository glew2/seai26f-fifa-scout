-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Group players by Skill moves, compare each group's OVR+ with
-- ezr's stats (ranks / same), and check the trend across groups.
-- (step1/step2 run and print when required, so we use ezr directly.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr, sm
for _, c in ipairs(tbl.cols.all) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Skill moves" then sm = c.at end end

-- OVR+ values per skill-moves level
local groups, levels = {}, {}
for _, r in ipairs(tbl.rows) do
  local k = r[sm]
  if not groups[k] then groups[k] = {}; levels[#levels + 1] = k end
  ezr.push(groups[k], r[ovr]) end
levels = ezr.sorted(levels)

local named = {}
for _, k in ipairs(levels) do named["sm" .. k] = groups[k] end
local rk = ezr.ranks(named, true).ranks   -- rank 0 = highest OVR

local median = function(t)
  t = ezr.sorted(t); return t[math.floor(#t / 2) + 1] end

print(("%-12s %5s %7s %7s %5s"):format(
  "skill moves", "n", "median", "mean", "rank"))
local meds = {}
for _, k in ipairs(levels) do
  local g = groups[k]
  meds[#meds + 1] = median(g)
  print(("%-12s %5d %7s %7s %5d"):format(
    ezr.show(k), #g, ezr.show(median(g)),
    ezr.show(ezr.adds(g).mu), rk["sm" .. k])) end

-- correlation between skill moves and OVR over all players
local x, y = ezr.adds(ezr.map(tbl.rows, sm)), ezr.adds(ezr.map(tbl.rows, ovr))
local cov = 0
for _, r in ipairs(tbl.rows) do
  cov = cov + (r[sm] - x.mu) * (r[ovr] - y.mu) end
local corr = cov / ((#tbl.rows - 1) * x:div() * y:div())
print(("correlation(skill moves, OVR) = %.3f"):format(corr))

-- yes if: positive correlation, top level beats bottom level on
-- median, and the two extreme groups are statistically different
local lo, hi = groups[levels[1]], groups[levels[#levels]]
local differ = not ezr.same(ezr.sorted(lo), ezr.sorted(hi))
local yes = corr > 0 and meds[#meds] > meds[1] and differ
print(("lowest vs highest skill-move group differ: %s"):format(
  tostring(differ)))

print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
