-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Our scouting method is ezr's active learner (TBL:holdout): on a train
-- half it labels only a few players (acquirer, guided by distance to
-- heaven over OVR+ high and Age- young), grows a tree on them, uses the
-- tree to rank the unseen test half, then checks the top few. Total
-- labels spent: the.budget (50).
-- The baseline gets the SAME budget: it looks at 50 players picked at
-- random and keeps the best of them.
-- Each treatment is repeated over 20 seeds. Every chosen player is graded
-- by ezr's wins (100 = best player in the pool, 0 = median player).
-- The two samples are compared with ezr.ranks (cohen + cliffs + ks must
-- all agree before two treatments count as the "same").
-- Verdict "yes" if our method ranks alone in first place.
-- Finally, run the method once on all 1,000 players and report the 10
-- best players it found.
local ezr = require"ezr"

local FILE    = "../../../data/fifa1000.csv"
local REPEATS = 20

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing OVR+ or Age- column")

local index = {}
for j, r in ipairs(tbl.rows) do index[r] = j - 1 end

local Y   = tbl:Y()
local win = tbl:wins()
local budget = ezr.the.budget

local function ours()
  return tbl:holdout() end

local function random()
  local seen = ezr.some(tbl.rows, budget)
  return ezr.keysort(seen, Y)[1] end

local results = {ezr = {}, random = {}}
for k = 1, REPEATS do
  ezr.srand(ezr.the.seed + k)
  ezr.push(results.ezr, win(ours()))
  ezr.srand(ezr.the.seed + k)
  ezr.push(results.random, win(random()))
end

local function pct(t, p)
  local s = ezr.sorted(t)
  return s[math.max(1, math.min(#s, math.floor(#s * p) + 1))] end

local rk = ezr.ranks(results, true)

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div(), age.mu, age:div()))
print(("budget: %d labelled players per try   repeats: %d"):format(budget, REPEATS))
print("")
print(("%-8s %6s %6s %6s %6s %6s %5s"):format(
  "method", "min", "25%", "median", "75%", "max", "rank"))
for _, name in ipairs{"ezr", "random"} do
  local t = results[name]
  print(("%-8s %6.1f %6.1f %6.1f %6.1f %6.1f %5d"):format(
    name, pct(t, 0), pct(t, 0.25), pct(t, 0.5), pct(t, 0.75),
    pct(t, 0.999), rk.ranks[name])) end
print("(scores are wins: 100 = best player in the pool, 0 = median player;")
print(" rank 0 = best; equal ranks mean statistically the same)")

local mOurs, mRand = pct(results.ezr, 0.5), pct(results.random, 0.5)
local yes = rk.ranks.ezr == 0 and rk.ranks.random > 0 and mOurs > mRand

-- picks: run the active learner once over everyone
ezr.srand(ezr.the.seed)
local lab = tbl:acquirer(budget)
local picks = {}
print("")
print(("Method's top 10 picks (from %d players it looked at):"):format(#lab))
print(("%4s %6s %5s %5s %7s %6s"):format("rank", "row", "OVR", "Age", "d2h", "wins"))
for k = 1, math.min(10, #lab) do
  local r = lab[k]
  picks[#picks + 1] = index[r]
  print(("%4d %6d %5s %5s %7.3f %6.1f"):format(
    k, index[r], ezr.show(r[ovr.at]), ezr.show(r[age.at]), Y(r), win(r))) end

print("")
if yes then
  print(("Answer: yes - with the same %d labels, the method's picks (median wins %.1f)"):format(
    budget, mOurs))
  print(("        beat random picks (median wins %.1f), and the gap is real."):format(mRand))
else
  print(("Answer: no - the method (median wins %.1f) does not reliably beat"):format(mOurs))
  print(("        random picks (median wins %.1f) with the same %d labels."):format(
    mRand, budget))
end

print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
  table.concat(picks, ", ") .. ']}')
