-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Split the 50-label budget in half. The method (ezr's active learner, as in
-- step1/4/6/7) spends 25 labels steering toward good (high OVR, low Age)
-- players; a random scout spends the other 25 on players drawn at random.
-- Both samples are scored by distance-to-heaven (d2h, 0 = best). ezr's stats
-- (cohen + cliffs + ks, via ezr.same and ezr.ranks) then say whether the
-- method's picks are really better than random ones. Picks = the method's
-- best 10 labelled players.
-- (Earlier steps are scripts that spend their own labels, so ezr is reused.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model
local ovr = t.cols.y[1].name == "OVR+" and t.cols.y[1] or t.cols.y[2]
local age = ovr == t.cols.y[1] and t.cols.y[2] or t.cols.y[1]

local idx = {}                          -- row ref -> 0-based row number
for j, r in ipairs(t.rows) do idx[r] = j - 1 end

local lab = t:acquirer(25)              -- the method: 25 labels
local rnd = ezr.some(t.rows, 25)        -- random scout: 25 labels
for _, r in ipairs(rnd) do t:disty(r) end
print(("labels spent: %d\n"):format(oracle.spent()))

-- score both after all labels are in (same normalization for both)
local Y = t:Y()
local ym = ezr.sorted(ezr.map(lab, Y))
local yr = ezr.sorted(ezr.map(rnd, Y))
local function summ(name, rows, ys)
  local o = ezr.adds(ezr.map(rows, function(r) return r[ovr.at] end)).mu
  local a = ezr.adds(ezr.map(rows, function(r) return r[age.at] end)).mu
  print(("%-8s n=%2d  best d2h %.3f  median d2h %.3f  mean d2h %.3f  mean OVR %.1f  mean Age %.1f"):format(
        name, #ys, ys[1], ys[math.floor(#ys/2)+1], ezr.adds(ys).mu, o, a)) end
summ("method", lab, ym)
summ("random", rnd, yr)

local same = ezr.same(ym, yr)
print(("\ncohen %.2f  cliffs %.2f  ks %.2f  -> %s"):format(
  ezr.cohen(ym, yr), ezr.cliffs(ym, yr), ezr.ks(ym, yr),
  same and "statistically the same" or "statistically different"))
local rk = ezr.ranks({method=ym, random=yr})
print("rank tiers (0 = lowest d2h): method " .. rk.ranks.method ..
      ", random " .. rk.ranks.random)

local verdict = (ezr.adds(ym).mu < ezr.adds(yr).mu and not same) and "yes" or "no"

-- the method's picks: its best 10 labelled players
local best = ezr.slice(ezr.keysort(lab, Y), 1, 10)
print(("\n%5s %6s %5s %5s"):format("row", "d2h", "OVR", "Age"))
local picks = {}
for _, r in ipairs(best) do
  print(("%5d %6.3f %5s %5s"):format(idx[r], t:disty(r),
        tostring(r[ovr.at]), tostring(r[age.at])))
  picks[#picks+1] = idx[r] end

print('{"verdict": "' .. verdict .. '", "picks": [' ..
      table.concat(picks, ", ") .. ']}')
