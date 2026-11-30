-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Skill moves is free to read, OVR is not. So spend the 50 labels on two far
-- apart groups: 25 random players with 2 stars and 25 with 4 or more stars.
-- 1-star players are left out: they look to be goalkeepers, whose low skill
-- moves reflect their position and would muddy the comparison.
-- (Earlier steps are scripts with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr = tbl.cols.y[1]

local skill
for _, c in ipairs(tbl.cols.x) do
  if c.name == "Skill moves" then skill = c end end

local function group(name, wanted)
  local pool = {}
  for _, row in ipairs(tbl.rows) do
    if wanted(row[skill.at]) then ezr.push(pool, row) end end
  local ys = ezr.map(ezr.some(pool, 25), function(row)
    tbl:label(row)
    return row[ovr.at] end)
  local stats = ezr.adds(ys)
  print(("%-14s %4d players, %2d labelled: mean OVR %.1f (sd %.1f)")
        :format(name, #pool, #ys, stats:mid(), stats:div()))
  return ezr.sorted(ys), stats:mid() end

print("Do more skill moves go with higher ratings? (1-star players excluded)\n")
local low,  lowMean  = group("2 skill moves",  function(s) return s == 2 end)
local high, highMean = group("4+ skill moves", function(s) return s >= 4 end)

local gap    = highMean - lowMean
local cohen  = ezr.cohen(high, low)
local cliffs = ezr.cliffs(high, low)
local ks     = ezr.ks(high, low)

print(("\nGap (4+ minus 2): %.1f OVR points"):format(gap))
print(("Cohen's d %.2f (noticeable if > 0.35)"):format(cohen))
print(("Cliff's delta %.2f (noticeable if > 0.195)"):format(cliffs))
print(("Kolmogorov-Smirnov %.2f (significant if > 1.36)"):format(ks))

-- Say yes only if the gap is upward and all three tests call it real
local yes = gap > 0 and cohen > 0.35 and cliffs > 0.195 and ks > 1.36

print(("\n%s (%d labels spent)"):format(
  yes and "Yes: players with more skill moves do tend to have higher ratings."
       or "No: these labels show no clear rise in rating with more skill moves.",
  oracle.spent()))
print("This is an association; it does not show that skill moves cause the rating.")
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
