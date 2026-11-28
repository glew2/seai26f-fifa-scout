-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Plan (budget: at most 50 labels in one run):
--   1. Pick a RANDOM ARM of 12 players up front, chosen from the free
--      columns only, with seeded random sampling.
--   2. Run the METHOD on the other 988 players with 38 labels:
--        a. ezr's acquirer (28 labels) steers toward heaven (high OVR,
--           young);
--        b. a regression tree on those labels ranks the unlabelled players;
--        c. we label the 10 most promising of them;
--        d. method picks = the 10 best of its own 38 labels, by d2h.
--   3. Label the random arm (12 labels). Total spend is 50.
--   4. Score every labelled player with one shared d2h, built from all
--      labels (0 = best).
--   5. Compare:
--        a. method picks vs random picks with ezr's same (cohen, cliffs,
--           ks), plus medians;
--        b. equal budget: a random scout with 38 labels would keep his best
--           10. We bootstrap that from the random arm (2000 draws). The
--           p-value is the share of draws that do at least as well as the
--           method. (Resampling cannot exceed the arm's best player, which
--           flatters the method, so (a) is the main test.)
--   6. Verdict "yes" only if (a) shows the method's picks are better
--      and different, and (b) gives p < 0.05.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local RAND   = 12
local ACQ    = 28
local CHECK  = 10
local PICKS  = 10
local BOOT   = 2000

ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(PATH))
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local ovrAt, ageAt = at["OVR+"], at["Age-"]

for _, r in ipairs(tbl.rows) do
  for _, c in ipairs(tbl.cols.x) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end

--------------------------------------------------------------------------
-- 1. random arm chosen up front (labels bought later)
--------------------------------------------------------------------------
local randRows = ezr.some(tbl.rows, RAND)
local inRand = {}
for _, r in ipairs(randRows) do inRand[r] = true end
local poolRows = {}
for _, r in ipairs(tbl.rows) do
  if not inRand[r] then poolRows[#poolRows+1] = r end
end

--------------------------------------------------------------------------
-- 2. the method, on the other players only
--------------------------------------------------------------------------
local mt = tbl:clone(poolRows)
mt.model = oracle.model
local lab = mt:acquirer(ACQ)
print(("method: acquirer labelled %d (spent %d of %d)")
      :format(#lab, oracle.spent(), BUDGET))

local tree = ezr.Tree(mt, lab)
local unl = {}
for _, r in ipairs(mt.rows) do
  if r[ovrAt] == "?" then unl[#unl+1] = r end
end
unl = ezr.keysort(unl, function(r) return tree:leaf(mt, r) end)
local checked = 0
for _, r in ipairs(unl) do
  if checked >= CHECK or oracle.spent() >= BUDGET - RAND then break end
  mt:disty(r)
  checked = checked + 1
end
local methodLab = {}
for _, r in ipairs(mt.rows) do
  if r[ovrAt] ~= "?" then methodLab[#methodLab+1] = r end
end
print(("method: labelled %d in total after checking the tree's top %d (spent %d)")
      :format(#methodLab, checked, oracle.spent()))

--------------------------------------------------------------------------
-- 3. random arm labels
--------------------------------------------------------------------------
local randLab = {}
for _, r in ipairs(randRows) do
  if oracle.spent() >= BUDGET then break end
  local l = oracle.label(idx[r])
  r[ovrAt], r[ageAt] = l["OVR+"], l["Age-"]
  randLab[#randLab+1] = r
end
print(("random arm: labelled %d (spent %d of %d)")
      :format(#randLab, oracle.spent(), BUDGET))

--------------------------------------------------------------------------
-- 4. one shared d2h over every label
--------------------------------------------------------------------------
local oN, aN = ezr.Num("OVR+"), ezr.Num("Age-")
for _, r in ipairs(methodLab) do oN:add(r[ovrAt]); aN:add(r[ageAt]) end
for _, r in ipairs(randLab)   do oN:add(r[ovrAt]); aN:add(r[ageAt]) end
local p = ezr.the.p
local function d2h(r)
  local d1 = math.abs(oN:norm(r[ovrAt]) - oN.heaven)
  local d2 = math.abs(aN:norm(r[ageAt]) - aN.heaven)
  return ((d1 ^ p + d2 ^ p) / 2) ^ (1 / p)
end

local methodSorted = ezr.keysort(methodLab, d2h)
local picks = ezr.slice(methodSorted, 1, PICKS)
local randPicks = ezr.slice(randLab, 1, PICKS)   -- random picking: take them as drawn

local function summary(rows, name)
  local o, a, d = ezr.Num(), ezr.Num(), {}
  for k, r in ipairs(rows) do o:add(r[ovrAt]); a:add(r[ageAt]); d[k] = d2h(r) end
  local s = ezr.sorted(d)
  print(("  %-22s n=%2d  mean OVR %5.1f  mean age %4.1f  mean d2h %.3f  median d2h %.3f")
        :format(name, #rows, o.mu, a.mu, ezr.adds(d).mu, s[math.floor(#s/2)+1]))
  return s, ezr.adds(d).mu
end

print("\nmethod picks (best first):")
print(("%4s %6s %6s %6s %7s"):format("rank", "row", "OVR+", "Age-", "d2h"))
for k, r in ipairs(picks) do
  print(("%4d %6d %6s %6s %7.3f"):format(k, idx[r], ezr.show(r[ovrAt]),
        ezr.show(r[ageAt]), d2h(r)))
end

print("\nrandom picks:")
for k, r in ipairs(randPicks) do
  print(("%4d %6d %6s %6s %7.3f"):format(k, idx[r], ezr.show(r[ovrAt]),
        ezr.show(r[ageAt]), d2h(r)))
end

print("\nsummary:")
local sm, mMean = summary(picks, "method picks")
local sr, rMean = summary(randPicks, "random picks")
summary(randLab, "random arm (all)")

--------------------------------------------------------------------------
-- 5a. statistical comparison
--------------------------------------------------------------------------
local medM, medR = sm[math.floor(#sm/2)+1], sr[math.floor(#sr/2)+1]
local same = ezr.same(sm, sr)
local better = medM < medR and mMean < rMean
print(("\nmethod vs random picks: cohen d=%.2f  cliffs=%.2f  ks=%.2f -> %s")
      :format(ezr.cohen(sm, sr), ezr.cliffs(sm, sr), ezr.ks(sm, sr),
              same and "statistically the SAME" or "DIFFERENT"))

local beat = 0
local rAll = {}
for k, r in ipairs(randLab) do rAll[k] = d2h(r) end
local rAllS = ezr.sorted(rAll)
local rMed = rAllS[math.floor(#rAllS/2)+1]
for _, v in ipairs(sm) do if v < rMed then beat = beat + 1 end end
print(("%d of %d method picks beat the random arm's median player")
      :format(beat, #sm))

--------------------------------------------------------------------------
-- 5b. equal-budget bootstrap: random scout labels 38, keeps best 10
--------------------------------------------------------------------------
local nDraw = #methodLab
local hits = 0
local bsum = 0
for _ = 1, BOOT do
  local t = {}
  for j = 1, nDraw do t[j] = rAll[ezr.rand(#rAll)] end
  table.sort(t)
  local s = 0
  for j = 1, PICKS do s = s + t[j] end
  s = s / PICKS
  bsum = bsum + s
  if s <= mMean then hits = hits + 1 end
end
local pval = (hits + 1) / (BOOT + 1)
print(("\nequal budget (%d labels, keep best %d), bootstrapped from the random arm:")
      :format(nDraw, PICKS))
print(("  random scout expected mean d2h %.3f vs method %.3f; p = %.4f")
      :format(bsum / BOOT, mMean, pval))

--------------------------------------------------------------------------
-- 6. verdict
--------------------------------------------------------------------------
local yes = better and (not same) and pval < 0.05
print(("\nAnswer: %s. %s"):format(yes and "YES" or "NO",
  yes and "The scouting method's picks are clearly better (higher rated, younger) than random picks."
       or "The method's picks are not reliably better than random picks on this evidence."))
print(("labels spent %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for _, r in ipairs(picks) do out[#out+1] = tostring(idx[r]) end
print(('{"verdict": "%s", "picks": [%s]}')
      :format(yes and "yes" or "no", table.concat(out, ", ")))
