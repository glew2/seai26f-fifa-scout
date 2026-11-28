-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Earlier steps are scripts, not modules, so requiring them would rerun them.
-- This step reuses the ezr calls they use: Tbl, csv, disty, keysort, plus
-- ezr's own scoring rig (holdout, wins) and stats (ranks: cohen+cliffs+ks).
-- Our method is ezr's holdout. It labels at most the.budget players on half
-- the data, grows a tree, then uses the tree to pick from the unseen half.
-- The random scout gets the same budget: label the.budget players at random
-- and keep the best one. Each pick is graded by wins (100 = best in the pool,
-- 0 = no better than the median player). We run 20 seeded trials of each.
-- Verdict is yes when ours ranks first and random ranks strictly lower.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

local win, R = tbl:wins(), 20
local ours, rnd, got = {}, {}, {}
for k = 1, R do
  ezr.srand(ezr.the.seed + k)
  local r = tbl:holdout()
  ezr.push(ours, win(r)); ezr.push(got, r)
  ezr.push(rnd, win(ezr.keysort(ezr.some(tbl.rows, ezr.the.budget), tbl:Y())[1]))
end

local rk = ezr.ranks({ours = ours, random = rnd}, true).ranks
local med = function(t) local s = ezr.sorted(t); return s[math.floor(#s/2)+1] end
print(("%d trials, budget=%d labels each"):format(R, ezr.the.budget))
print(("%-8s %8s %8s %5s"):format("method", "median", "mean", "rank"))
for _, k in ipairs{"ours", "random"} do
  local t = k == "ours" and ours or rnd
  print(("%-8s %8.1f %8.1f %5d"):format(k, med(t), ezr.adds(t).mu, rk[k])) end
local ok = rk.ours == 0 and rk.random > 0

-- our picks: distinct holdout winners, closest to heaven first
local seen, picks = {}, {}
print(("%5s %5s %5s %6s"):format("row", ovr.name, age.name, "d2h"))
for _, r in ipairs(ezr.keysort(got, tbl:Y())) do
  if not seen[r] and #picks < 10 then
    seen[r] = true; picks[#picks+1] = idx[r]
    print(("%5d %5s %5s %6.3f"):format(idx[r], ezr.show(r[ovr.at]),
          ezr.show(r[age.at]), tbl:disty(r))) end end
print(("ours beats random: %s"):format(tostring(ok)))

print('{"verdict": "' .. (ok and "yes" or "no") .. '", "picks": [' ..
      table.concat(picks, ", ") .. ']}')
