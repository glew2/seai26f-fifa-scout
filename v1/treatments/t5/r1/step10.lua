-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Our scouting method (built from ezr) works like a careful scout with
-- limited time:
--   1. look closely at only BUDGET players, chosen by active learning
--      (ezr's acquirer culls the pool toward the good+young pole);
--   2. grow a small tree on those few labelled players that says which
--      stats go with good+young (low distance to heaven, d2h);
--   3. use that tree to rank players it has NEVER looked at, and pick the
--      top 10.
-- The honest test: repeat REPEATS times. Each time, split the players in
-- half at random. The method learns on one half and picks 10 from the other
-- (unseen) half. The random baseline picks 10 from that same unseen half.
-- Both are graded with ezr's `wins` grader on the unseen half: 100 = as good
-- as the best player there, 0 = no better than the median player.
-- A third, informational baseline "random+look" spends the same label
-- budget on random players of the unseen half and keeps their best 10.
-- ezr's `ranks` (cohen + cliffs + ks must all agree) decides whether the
-- gap is real. Verdict "yes" only when the method ranks strictly better
-- than random picking.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local floor = math.floor
local BUDGET  = 40   -- players the method may look at closely
local PICKS   = 10   -- players picked
local REPEATS = 20   -- random train/test splits

local t = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing goal columns")

local id = {}
for j, r in ipairs(t.rows) do id[r] = j - 1 end

-- the scouting method: learn on `learnRows`, pick from `pool` without
-- looking at the pool's goals
local function scout(learnRows, pool)
  local sub = t:clone(learnRows)
  local lab = sub:acquirer(BUDGET)          -- best first
  local tree = ezr.Tree(sub, lab)
  local best = lab[1]
  local ranked = ezr.keysort(pool, function(r)
    return tree:leaf(sub, r) + 1e-4 * sub:distx(r, best) end)
  return ezr.slice(ranked, 1, PICKS), #lab, tree, sub end

local function mean(xs)
  local s = 0
  for _, x in ipairs(xs) do s = s + x end
  return #xs > 0 and s / #xs or 0 end

local function median(xs)
  local s = ezr.sorted(xs)
  return s[floor(#s / 2) + 1] end

local results = { scout = {}, random = {}, ["random+look"] = {} }
local beats, used = 0, 0

print(("players: %d   method looks at %d players, picks %d; %d random splits")
  :format(#t.rows, BUDGET, PICKS, REPEATS))
print("score = mean 'wins' of the 10 picks on unseen players " ..
      "(100 = best there, 0 = median)")
print("")
print(("%6s %8s %8s %12s"):format("split", "scout", "random", "random+look"))

for rep = 1, REPEATS do
  local rows = ezr.shuffle(t.rows)
  local n = floor(#rows / 2)
  local train, test = ezr.slice(rows, 1, n), ezr.slice(rows, n + 1)
  local grade = t:wins(test)

  local picks, nlab = scout(train, test)
  used = nlab
  local s1 = mean(ezr.map(picks, grade))

  local rnd = ezr.some(test, PICKS)
  local s2 = mean(ezr.map(rnd, grade))

  local looked = ezr.some(test, BUDGET)
  local best10 = ezr.slice(ezr.keysort(looked, t:Y()), 1, PICKS)
  local s3 = mean(ezr.map(best10, grade))

  results.scout[rep] = s1
  results.random[rep] = s2
  results["random+look"][rep] = s3
  if s1 > s2 then beats = beats + 1 end
  print(("%6d %8.1f %8.1f %12.1f"):format(rep, s1, s2, s3))
end

print("")
print(("%-12s %8s %8s %8s"):format("method", "mean", "median", "rank"))
local rk = ezr.ranks(results, true)
for _, k in ipairs({ "scout", "random+look", "random" }) do
  print(("%-12s %8.1f %8.1f %8d"):format(
    k, mean(results[k]), median(results[k]), rk.ranks[k])) end
print("(rank 0 = best; equal ranks = not significantly different)")

local a, b = ezr.sorted(results.scout), ezr.sorted(results.random)
print("")
print(("scout vs random: scout better in %d/%d splits;  cohen %.2f  cliffs %.2f  ks %.2f")
  :format(beats, REPEATS, ezr.cohen(a, b), ezr.cliffs(a, b), ezr.ks(a, b)))

local yes = rk.ranks.scout < rk.ranks.random and
            mean(results.scout) > mean(results.random)

-- final picks: learn on everyone, pick from everyone
local picks, nlab, tree, sub = scout(t.rows, t.rows)
print("")
print("Decision tree learned from the players the method looked at:")
tree:show(sub)
print("")
print(("Final picks (method looked at %d of %d players):"):format(nlab, #t.rows))
local Y = t:Y()
print(("%5s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
local ids = {}
for _, r in ipairs(picks) do
  ids[#ids + 1] = id[r]
  print(("%5d %5s %5s %6.3f"):format(id[r], tostring(r[ovr.at]),
    tostring(r[age.at]), Y(r))) end

print("")
if yes then
  print(("Answer: YES. On unseen players the method's picks score %.1f vs %.1f " ..
    "for random picks, and the gap is statistically real.")
    :format(mean(results.scout), mean(results.random)))
else
  print(("Answer: NO. The method's picks score %.1f vs %.1f for random picks; " ..
    "the gap is not clearly real.")
    :format(mean(results.scout), mean(results.random)))
end
print(("For context, 'random+look' (closely checking %d random players and " ..
  "keeping the best %d) scores %.1f."):format(BUDGET, PICKS,
  mean(results["random+look"])))

local parts = {}
for k, v in ipairs(ids) do parts[k] = tostring(v) end
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
  table.concat(parts, ", ") .. ']}')
