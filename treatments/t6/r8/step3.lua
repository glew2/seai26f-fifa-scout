-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Label 25 random outfield players with few skill moves (1-2) and 25 with many
-- (3-5), then check that the gap in OVR+ is positive and more than noise.
-- (Earlier steps are scripts that spend labels when required, so this reuses
-- ezr directly.)
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local OVR, SKILL = at["OVR+"], at["Skill moves"]

-- Goalkeepers are left out: they have almost no skill moves because of their
-- position, which would distort the comparison. (Same keeper test as step2.)
local few, many = {}, {}
for _, r in ipairs(tbl.rows) do
  if not (r[at.PAC] == r[at["GK Diving"]] and
          r[at.SHO] == r[at["GK Handling"]]) then
    ezr.push(r[SKILL] <= 2 and few or many, r) end end

local levels = {}
local function buy(rows)
  return ezr.sorted(ezr.map(ezr.some(rows, 25), function(r)
    tbl:label(r)
    levels[r[SKILL]] = levels[r[SKILL]] or ezr.Num()
    levels[r[SKILL]]:add(r[OVR])
    return r[OVR] end)) end

local lo, hi = buy(few), buy(many)
local loMean, hiMean = ezr.adds(lo).mu, ezr.adds(hi).mu
local real = not ezr.same(lo, hi)
local verdict = (hiMean > loMean and real) and "yes" or "no"

print(("Labels bought: %d of 50 (outfield players only)\n"):format(oracle.spent()))
print("skill moves  players  average OVR")
for s = 1, 5 do
  if levels[s] then
    print(("%11d  %7d  %11.1f"):format(s, levels[s].n, levels[s].mu)) end end

print(("\nFew  (1-2): %d players, average OVR %.1f"):format(#lo, loMean))
print(("Many (3-5): %d players, average OVR %.1f"):format(#hi, hiMean))
print(("Gap: %+.1f OVR points"):format(hiMean - loMean))
print(("Effect size: Cohen %.2f, Cliff's delta %.2f, KS %.2f"):format(
      ezr.cohen(lo, hi), ezr.cliffs(lo, hi), ezr.ks(lo, hi)))
print("Is the difference more than noise? " .. (real and "yes" or "no"))
print(verdict == "yes"
  and "Answer: yes, players with more skill moves tend to be rated higher."
  or  "Answer: no, this sample does not show higher ratings for more skill moves.")
print("This is an association; it does not show that skill moves cause the rating.")

print('{"verdict": "' .. verdict .. '"}')
