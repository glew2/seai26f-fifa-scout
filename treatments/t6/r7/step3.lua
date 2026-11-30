-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Goalkeepers are set aside: they are rated on different stats, so mixing
-- them in could create (or hide) a link that says nothing about dribbling tricks.
-- step1/step2 export no functions (requiring them would rerun them and spend
-- labels), so this reuses their ezr + oracle setup and step2's keeper rule.
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))

local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local SKILL = at["Skill moves"]

local function keeper(row) return row[at["PAC"]] == row[at["GK Diving"]] end

-- 1. split outfield players on the free column
local low, high, id, keepers = {}, {}, {}, 0
for n, row in ipairs(tbl.rows) do
  id[row] = n - 1
  if keeper(row) then keepers = keepers + 1
  else ezr.push(row[SKILL] >= 3 and high or low, row) end end

-- 2. buy 25 random ratings from each side (random, so the comparison is fair)
local levels = {}
local function ratings(rows)
  return ezr.map(ezr.some(rows, 25), function(row)
    local ovr = oracle.label(id[row])["OVR+"]
    local k = row[SKILL]
    levels[k] = levels[k] or ezr.Num()
    levels[k]:add(ovr)
    return ovr end) end

local lo = ezr.sorted(ratings(low))
local hi = ezr.sorted(ratings(high))

-- 3. is the gap real, or could it be luck?
local a, b   = ezr.adds(lo), ezr.adds(hi)
local gap    = b.mu - a.mu
local cohen  = ezr.cohen(lo, hi)
local cliffs = ezr.cliffs(lo, hi)
local ks     = ezr.ks(lo, hi)
local yes    = gap > 0 and cohen > 0.35 and cliffs > 0.195 and ks > 1.36

print(("Outfield players only (%d goalkeepers set aside). Labels bought: %d.")
      :format(keepers, oracle.spent()))
print("\nskill moves   group      n  mean OVR")
print(("1-2           %5d   %4d  %8.1f"):format(#low, a.n, a.mu))
print(("3-5           %5d   %4d  %8.1f"):format(#high, b.n, b.mu))

print("\nBy level, among the labelled players (small counts are rough):")
for k = 1, 5 do
  if levels[k] then
    print(("  %d skill moves: n=%2d  mean OVR %.1f")
          :format(k, levels[k].n, levels[k].mu)) end end

print(("\nGap (3-5 minus 1-2): %+.1f OVR points"):format(gap))
print(("Effect size: Cohen %.2f (needs > 0.35), Cliff's delta %.2f (needs > 0.195)")
      :format(cohen, cliffs))
print(("Luck check: KS %.2f (needs > 1.36)"):format(ks))
print(yes and
  "\nAnswer: yes, outfield players with more skill moves tend to be rated higher." or
  "\nAnswer: no, this sample shows no clear rise in rating with more skill moves.")
print("This is an association; it does not show that learning tricks raises a rating.")

print(yes and '{"verdict": "yes"}' or '{"verdict": "no"}')
