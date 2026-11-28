-- step10.lua: "Does our scouting method beat just picking players at random?"
-- "Good" means the same as in step1: a small distance to heaven over the
-- goals (OVR+ high, Age- low). Our method is ezr's active learner
-- (acquirer): it labels only a few players, building a tree from them to
-- rank the unseen half (holdout). The rival labels the same number of
-- players picked at random, then does the same. Each run's final pick is
-- graded by wins: 100 means the best in the pool, 0 means a median player.
-- REPEATS runs per method, each on the same seed for both. The results
-- are compared with ezr's ranks/same stats. Verdict is "yes" only if our
-- method ranks first and random ranks lower.
-- The 10 picks are the best 10 labelled by acquirer on all of fifa1000.
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

local REPEATS = 20

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

-- row object -> row number (0-based, data rows only)
local id = {}
for i, r in ipairs(tbl.rows) do id[r] = i - 1 end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end end

local win = tbl:wins()
local randomly = function(t2, cap) return ezr.some(t2.rows, cap) end

local res = {ezr = {}, random = {}}
for k = 1, REPEATS do
  ezr.srand(ezr.the.seed + k); ezr.push(res.ezr, win(tbl:holdout()))
  ezr.srand(ezr.the.seed + k); ezr.push(res.random, win(tbl:holdout(randomly))) end

local rk = ezr.ranks(res, true).ranks   -- rank 0 = most wins
local median = function(t)
  t = ezr.sorted(t); return t[math.floor(#t / 2) + 1] end

print(("budget %d labels, %d runs each"):format(ezr.the.budget, REPEATS))
print(("%-8s %7s %7s %5s"):format("method", "median", "mean", "rank"))
for _, k in ipairs{"ezr", "random"} do
  print(("%-8s %7s %7s %5d"):format(k, ezr.show(median(res[k])),
    ezr.show(ezr.adds(res[k]).mu), rk[k])) end

local yes = rk.ezr == 0 and rk.random > 0

-- our picks: the best 10 players the active learner labels
ezr.srand(ezr.the.seed)
local lab = tbl:acquirer(ezr.the.budget)
print(("%-5s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
local picks = {}
for _, r in ipairs(ezr.slice(lab, 1, 10)) do
  picks[#picks + 1] = id[r]
  print(("%-5d %5s %5s %6.3f"):format(
    id[r], ezr.show(r[ovr]), ezr.show(r[age]), tbl:disty(r))) end

print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
  table.concat(picks, ", ") .. ']}')
