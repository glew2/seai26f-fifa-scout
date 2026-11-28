-- step10.lua: "Does our scouting method beat just picking players at random?"
--
-- The scout's real limit is time. He cannot watch all 1,000 players,
-- only about 50 (ezr's `budget`). So the fair question is: with the
-- SAME 50 looks, does our method find better players than 50 random
-- looks?
--
-- "Better" means distance to heaven (d2h) over the goals OVR+
-- (maximize) and Age- (minimize), as in steps 1, 4 and 6. Each final
-- pick is graded by ezr's `wins` grader against the whole pool:
-- 100 = the best player in the pool, 0 = no better than the median.
--
-- Treatments, each repeated REPEATS times with a different seed:
--   * method : ezr's holdout rig. Active learning (acquirer) labels 45
--              players from a training half. A tree is grown on them.
--              The tree ranks the unseen test half, and the top 5 of
--              that ranking are labelled. That is 50 looks in all.
--   * random : label 50 players chosen at random; keep the best one.
-- The two score lists are compared with ezr's ranks(), which uses
-- cohen + cliffs + ks. Verdict "yes" if the method gets the better
-- median AND the gap is statistically real.
--
-- The 10 picks: run the method's acquirer once, budget 50, over all
-- players. Then report the 10 best of the players it chose to look at.

local ezr = require"ezr"

local FILE    = "../../../data/fifa1000.csv"
local REPEATS = 20

-- load, remembering 0-based row numbers ------------------------------
local header, rows = nil, {}
for r in ezr.csv(FILE) do
  if header then rows[#rows + 1] = r else header = r end end

local tbl = ezr.Tbl({header})
local rowid = {}
for j, r in ipairs(rows) do tbl:add(r); rowid[r] = j - 1 end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

local BUDGET = ezr.the.budget
local grade  = tbl:wins()

local function median(t)
  local s = ezr.sorted(t)
  return s[math.floor(#s / 2) + 1] end

local function mean(t)
  local n = 0
  for _, v in ipairs(t) do n = n + v end
  return n / math.max(1, #t) end

-- random baseline: best of BUDGET random looks
local function randomPick()
  local look = ezr.some(tbl.rows, BUDGET)
  return ezr.keysort(look, tbl:Y())[1] end

-- experiment ----------------------------------------------------------
local scores = {method = {}, random = {}}
local d2hs   = {method = {}, random = {}}
for k = 1, REPEATS do
  ezr.srand(ezr.the.seed + k)
  local m = tbl:holdout()
  ezr.srand(ezr.the.seed + 1000 + k)
  local r = randomPick()
  table.insert(scores.method, grade(m))
  table.insert(scores.random, grade(r))
  table.insert(d2hs.method, tbl:disty(m))
  table.insert(d2hs.random, tbl:disty(r))
end

local rk = ezr.ranks(scores, true)   -- bigger wins score is better

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #tbl.rows, ovr:mid(), ovr:div(), age:mid(), age:div()))
print(("budget: %d looks per trial   trials: %d per treatment"):format(
  BUDGET, REPEATS))
print("score = wins (100 = best player in pool, 0 = median player)")
print("")
print(("%-8s %7s %7s %7s %7s %9s %5s"):format(
  "treat", "median", "mean", "min", "max", "mean d2h", "rank"))
for _, k in ipairs({"method", "random"}) do
  local s = ezr.sorted(scores[k])
  print(("%-8s %7.1f %7.1f %7.1f %7.1f %9.3f %5d"):format(
    k, median(s), mean(s), s[1], s[#s], mean(d2hs[k]), rk.ranks[k])) end
print("(rank 0 = best; equal ranks = statistically the same)")
print("")

local sm, sr = ezr.sorted(scores.method), ezr.sorted(scores.random)
print(("cohen d %.2f   cliffs delta %.2f   ks %.2f   same? %s"):format(
  ezr.cohen(sm, sr), ezr.cliffs(sm, sr), ezr.ks(sm, sr),
  tostring(ezr.same(sm, sr))))
print("")

local yes = median(sm) > median(sr) and
            rk.ranks.method < rk.ranks.random

-- the method's 10 picks over the whole pool ---------------------------
ezr.srand(ezr.the.seed)
local lab = tbl:acquirer(BUDGET)      -- best first
local picks = {}
print(("The method's top 10 after %d looks over all players:"):format(#lab))
print(("%4s %6s %5s %5s %8s"):format("rank", "row", "OVR", "Age", "d2h"))
for i = 1, math.min(10, #lab) do
  local r = lab[i]
  picks[#picks + 1] = rowid[r]
  print(("%4d %6d %5s %5s %8.3f"):format(
    i, rowid[r], tostring(r[ovr.at]), tostring(r[age.at]), tbl:disty(r)))
end
print("")

if yes then
  print("Answer: YES. With the same number of looks, our method finds")
  print("better (higher rated, younger) players than random picking, and")
  print("the gap is statistically real, not luck.")
else
  print("Answer: NO. With the same number of looks, our method is not")
  print("reliably better than random picking; any gap could be luck.")
end

local out = {}
for _, v in ipairs(picks) do out[#out + 1] = tostring(v) end
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
      table.concat(out, ", ") .. ']}')
