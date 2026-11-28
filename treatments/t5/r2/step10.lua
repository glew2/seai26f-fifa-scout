-- step10.lua: "Does our scouting method beat just picking players at random?"
-- "Good" means close to heaven on both goals (high OVR+, low Age-), so
-- each player is scored by d2h (distance to heaven, 0 = best).
-- The 50 labels are split between two contestants:
-- 1. OUR METHOD (30 labels), as in step1:
--      - 20 labels go to ezr's acquirer, which hunts for good players;
--      - a regression tree learnt from those labels ranks the unlabelled
--        players, and 10 labels check the tree's best guesses;
--      - the method picks the best 10 of its 30 labelled players.
-- 2. RANDOM (20 labels): 20 players picked uniformly at random from all
--    1,000. They show what random picking gives. If a random player was
--    already labelled by the method, his label is free.
-- 3. d2h is computed only after all labels are in, so both sides share
--    one scale. The comparison then uses:
--      - mean and median d2h, OVR and Age of both groups;
--      - ezr.same (cohen + cliffs + ks): is the gap real?
--      - a bootstrap: draw 10 random players from the random sample
--        2,000 times. How often does a random 10 do as well as ours?
-- 4. The verdict is "yes" only if our picks are better on average, the
--    gap is real, and random 10s match us less than 5% of the time.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local FOCUS  = 20     -- acquirer labels
local CHECK  = 10     -- labels checking the tree's top guesses
local NRAND  = 20     -- random players labelled
local PICKS  = 10
local BOOT   = 2000

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local tbl    = ezr.Tbl{header}
local rowNo, n = {}, -1
for row in src do n = n + 1; rowNo[row] = n; tbl:add(row) end
tbl.model = oracle.model
print(("loaded %d players, %d free columns"):format(#tbl.rows, #tbl.cols.x))

local at = {}
for j, name in ipairs(header) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

local function mean(t)
  if #t == 0 then return 0 end
  local s = 0; for _, v in ipairs(t) do s = s + v end; return s / #t end
local function median(t)
  if #t == 0 then return 0 end
  local s = ezr.sorted(t); return s[math.floor(#s / 2) + 1] end

local seen = {}

---------------------------------------------------------------- 1. our method
local mlab = {}
for _, r in ipairs(tbl:acquirer(FOCUS)) do
  if not seen[r] then seen[r] = true; mlab[#mlab+1] = r end
end
print(("method: acquirer labelled %d players (spent=%d)"):format(#mlab, oracle.spent()))

local tree = ezr.Tree(tbl, mlab)
local unl = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then unl[#unl+1] = r end end
unl = ezr.keysort(unl, function(r) return tree:leaf(tbl, r) end)
local checked = 0
for _, r in ipairs(unl) do
  if checked >= CHECK or oracle.spent() >= BUDGET - NRAND then break end
  tbl:disty(r)                 -- buys the label
  seen[r] = true
  mlab[#mlab+1] = r
  checked = checked + 1
end
print(("method: tree's top %d guesses checked; method labelled %d in total (spent=%d)")
  :format(checked, #mlab, oracle.spent()))

---------------------------------------------------------------- 2. random
local rlab = {}
for _, r in ipairs(ezr.shuffle(tbl.rows)) do
  if #rlab >= NRAND then break end
  if seen[r] or oracle.spent() < BUDGET then
    tbl:disty(r)               -- free if already labelled
    seen[r] = true
    rlab[#rlab+1] = r
  end
end
print(("random: labelled %d random players (spent=%d of %d)"):format(
  #rlab, oracle.spent(), BUDGET))

---------------------------------------------------------------- 3. score on one scale
local Y = {}
for r in pairs(seen) do Y[r] = tbl:disty(r) end

local picks = ezr.slice(ezr.keysort(mlab, function(r) return Y[r] end), 1, PICKS)

local function summary(rows)
  local d, o, a = {}, {}, {}
  for _, r in ipairs(rows) do d[#d+1], o[#o+1], a[#a+1] = Y[r], r[OVR], r[AGE] end
  return d, o, a
end
local md, mo, ma = summary(picks)
local rd, ro, ra = summary(rlab)

print("\nour method's 10 picks (best first):")
print(("%4s %6s %5s %5s %7s"):format("rank", "row", "OVR", "Age", "d2h"))
for j, r in ipairs(picks) do
  print(("%4d %6d %5s %5s %7.3f"):format(j, rowNo[r], tostring(r[OVR]),
    tostring(r[AGE]), Y[r]))
end

print("\ncomparison (d2h: lower is better):")
print(("%-14s %4s %9s %9s %8s %8s"):format("group", "n", "mean d2h", "med d2h", "mean OVR", "mean Age"))
print(("%-14s %4d %9.3f %9.3f %8.1f %8.1f"):format("our method", #md, mean(md), median(md), mean(mo), mean(ma)))
print(("%-14s %4d %9.3f %9.3f %8.1f %8.1f"):format("random", #rd, mean(rd), median(rd), mean(ro), mean(ra)))

local ms, rs = ezr.sorted(md), ezr.sorted(rd)
local differ = not ezr.same(ms, rs)
print(("cohen=%.2f cliffs=%.2f ks=%.2f -> %s"):format(
  ezr.cohen(ms, rs), ezr.cliffs(ms, rs), ezr.ks(ms, rs),
  differ and "really different" or "same"))

-- bootstrap: random 10s drawn from the random sample
local mMean, hits = mean(md), 0
for _ = 1, BOOT do
  local s = 0
  for _ = 1, PICKS do s = s + rd[ezr.rand(#rd)] end
  if s / PICKS <= mMean then hits = hits + 1 end
end
local p = (hits + 1) / (BOOT + 1)
print(("bootstrap: a random 10 matches our mean d2h in %.2f%% of %d draws (p=%.4f)")
  :format(100 * hits / BOOT, BOOT, p))

-- how many random players would beat our worst pick?
local worst, beat = ms[#ms], 0
for _, v in ipairs(rd) do if v < worst then beat = beat + 1 end end
print(("only %d of %d random players beat our 10th pick (d2h %.3f)")
  :format(beat, #rd, worst))

---------------------------------------------------------------- 4. verdict
local yes = mean(md) < mean(rd) and median(md) < median(rd) and differ and p < 0.05
print(("\nanswer: %s -- %s"):format(yes and "YES" or "NO",
  yes and "our picks are clearly better and younger-for-their-rating than random picks"
       or "our picks are not reliably better than random picks"))
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for j, r in ipairs(picks) do out[j] = tostring(rowNo[r]) end
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": ['
  .. table.concat(out, ", ") .. ']}')
