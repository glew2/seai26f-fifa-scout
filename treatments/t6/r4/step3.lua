-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Stratify the 1,000 players by the free "Skill moves" column, then buy OVR+
-- for an equal share of players from each level (50 labels max). Compare the
-- levels with ezr's stats: ezr.ranks puts the levels in rank tiers, and
-- ezr.same (cohen + cliffs + ks) tests low-skill-move vs high-skill-move players.
-- (step1/step2 are scripts that spend their own labels, so we reuse ezr itself.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local sm
for _, c in ipairs(t.cols.x) do if c.name == "Skill moves" then sm = c end end

-- row numbers (1-based) grouped by skill-move level, shuffled
local groups = {}
for j, r in ipairs(t.rows) do
  local v = r[sm.at]
  groups[v] = groups[v] or {}
  ezr.push(groups[v], j) end
local levels = ezr.sorted(ezr.kap(groups, function(k) return k end))
for _, v in ipairs(levels) do groups[v] = ezr.shuffle(groups[v]) end

-- round-robin over levels: equal labels per level, 50 in total
local ovr, at, left = {}, {}, true
for _, v in ipairs(levels) do ovr[v], at[v] = {}, 0 end
while oracle.spent() < 50 and left do
  left = false
  for _, v in ipairs(levels) do
    if oracle.spent() < 50 and at[v] < #groups[v] then
      at[v] = at[v] + 1
      ezr.push(ovr[v], oracle.label(groups[v][at[v]] - 1)["OVR+"])
      left = true end end end

print(("labels spent: %d\n"):format(oracle.spent()))
print(("%6s %6s %6s %8s %8s"):format("skill", "pop", "n", "median", "mean"))
local d = {}
for _, v in ipairs(levels) do
  local s = ezr.sorted(ovr[v])
  if #s > 0 then
    d["sm=" .. v] = s
    print(("%6s %6d %6d %8s %8.2f"):format(v, #groups[v], #s,
          tostring(s[math.floor(#s/2) + 1]), ezr.adds(s).mu)) end end

local rk = ezr.ranks(d, true)
print("\nrank tiers (0 = highest OVR):")
for _, k in ipairs(ezr.keys(rk.ranks)) do print("  " .. k, rk.ranks[k]) end

-- low half of the levels vs high half
local n, lo, hi = #levels, {}, {}
for j, v in ipairs(levels) do
  for _, x in ipairs(ovr[v]) do
    if j <= math.floor(n/2) then ezr.push(lo, x)
    elseif j > n - math.floor(n/2) then ezr.push(hi, x) end end end
lo, hi = ezr.sorted(lo), ezr.sorted(hi)
local mlo, mhi = ezr.adds(lo).mu, ezr.adds(hi).mu
local same = ezr.same(lo, hi)
print(("\nfew skill moves:  n=%d mean OVR %.2f"):format(#lo, mlo))
print(("many skill moves: n=%d mean OVR %.2f"):format(#hi, mhi))
print(("cohen %.2f  cliffs %.2f  ks %.2f  -> %s"):format(
  ezr.cohen(lo, hi), ezr.cliffs(lo, hi), ezr.ks(lo, hi),
  same and "statistically the same" or "statistically different"))

local verdict = (mhi > mlo and not same) and "yes" or "no"
print('{"verdict": "' .. verdict .. '"}')
