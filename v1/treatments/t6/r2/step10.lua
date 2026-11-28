-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Our method is ezr's active learner (acquirer): it looks closely at only
-- `budget` players (the labels it spends), then picks the 10 best it saw.
-- Two random scouts are the baselines: one picks 10 players blind, one
-- looks at `budget` random players and keeps the best 10 of those.
-- Each pick list is graded by ezr's wins (100 = best player in the pool,
-- 0 = no better than the median). Repeat 20 times on different seeds, then
-- rank the three scouts with ezr's stats (ranks/same = cohen+cliffs+ks).
-- (Earlier steps are scripts, not modules, so only ezr is required.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local Y, wins = tbl:Y(), tbl:wins()
local B, PICK, REPEATS = ezr.the.budget, 10, 20

local id = {}                       -- row ref -> 0-based row number
for j, r in ipairs(tbl.rows) do id[r] = j - 1 end

local function ours()   return ezr.slice(tbl:acquirer(B), 1, PICK) end
local function blind()  return ezr.some(tbl.rows, PICK) end
local function looked() return ezr.slice(ezr.keysort(ezr.some(tbl.rows, B), Y),
                                         1, PICK) end
local function grade(picks) return ezr.adds(ezr.map(picks, wins)):mid() end

local results = {ours = {}, random10 = {}, random50 = {}}
for k = 1, REPEATS do
  ezr.srand(ezr.the.seed + k)
  ezr.push(results.ours,     grade(ours()))
  ezr.push(results.random10, grade(blind()))
  ezr.push(results.random50, grade(looked())) end

local rk = ezr.ranks(results, true)          -- big=true: more wins is better
print(("Players: %d   labels per scout: %d   trials: %d"):format(
  #tbl.rows, B, REPEATS))
print(("%-9s %5s %7s %7s %5s"):format("scout", "rank", "meanWin", "medWin", "n"))
for _, k in ipairs(ezr.keys(results)) do
  local s = ezr.sorted(results[k])
  print(("%-9s %5d %7.1f %7.1f %5d"):format(
    k, rk.ranks[k], ezr.adds(s):mid(), s[math.floor(#s/2)+1], #s)) end

local function beats(other)
  return rk.ranks.ours < rk.ranks[other] end
local verdict = (beats("random10") and beats("random50")) and "yes" or "no"
print(("Ours beats blind random? %s   beats random with same labels? %s"):format(
  tostring(beats("random10")), tostring(beats("random50"))))

-- the method's 10 picks on the default seed
ezr.srand(ezr.the.seed)
local picks = ezr.map(ours(), function(r) return id[r] end)
print(("%6s %5s %4s %6s"):format("row", "OVR", "Age", "d2h"))
for _, k in ipairs(picks) do
  local r = tbl.rows[k + 1]
  print(("%6d %5s %4s %6.3f"):format(
    k, ezr.show(r[tbl.cols.y[1].at]), ezr.show(r[tbl.cols.y[2].at]), Y(r))) end

print('{"verdict": "' .. verdict .. '", "picks": [' ..
      table.concat(picks, ", ") .. ']}')
