-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Skill moves is a free column, but OVR+ costs a label. So:
-- 1. Group all 1,000 players by skill moves (1..5 stars).
-- 2. Spend the 50 labels evenly across those groups, picking players
--    at random inside each group. This is a stratified sample, so
--    rare star levels are not drowned out by common ones.
-- 3. Compare OVR+ across the groups:
--      - Spearman rank correlation, with a permutation test;
--      - ezr's ranks (cohen + cliffs + ks) per star level;
--      - low (1-2 stars) against high (4-5 stars) using ezr.same.
-- 4. Say "yes" only if the trend is positive, unlikely to be chance,
--    and low and high groups are really different.
-- A free-column sanity check runs over all 1,000 players, at no cost.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local rows   = {}
for r in src do rows[#rows+1] = r end
local at = {}
for j, name in ipairs(header) do at[name] = j end
local SM, OVR, AGE = at["Skill moves"], at["OVR+"], at["Age-"]
print(("loaded %d players"):format(#rows))

---------------------------------------------------------------- helpers
local function mean(t) local s = 0; for _, v in ipairs(t) do s = s + v end; return s / #t end
local function median(t) local s = ezr.sorted(t); return s[math.floor(#s/2) + 1] end
local function rank(xs)
  local idx = {}
  for i = 1, #xs do idx[i] = i end
  table.sort(idx, function(a, b) return xs[a] < xs[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and xs[idx[j+1]] == xs[idx[i]] do j = j + 1 end
    local avg = (i + j) / 2
    for k = i, j do r[idx[k]] = avg end
    i = j + 1
  end
  return r
end
local function pearson(x, y)
  local mx, my = mean(x), mean(y)
  local sxy, sxx, syy = 0, 0, 0
  for i = 1, #x do
    local a, b = x[i] - mx, y[i] - my
    sxy, sxx, syy = sxy + a*b, sxx + a*a, syy + b*b
  end
  return sxy / (math.sqrt(sxx * syy) + 1e-32)
end
local function spearman(x, y) return pearson(rank(x), rank(y)) end

---------------------------------------------------------------- 1. strata (free)
local groups, levels = {}, {}
for i, r in ipairs(rows) do
  local s = r[SM]
  if type(s) == "number" then
    if not groups[s] then groups[s] = {}; levels[#levels+1] = s end
    table.insert(groups[s], i)
  end
end
table.sort(levels)
print("\nplayers per skill-move level (free column, all players):")
for _, s in ipairs(levels) do print(("  %d stars: %4d players"):format(s, #groups[s])) end

-- free sanity check: skill moves vs mean of best-3 face stats, over all players
do
  local MAIN = {"PAC","SHO","PAS","DRI","DEF","PHY"}
  local xs, ys = {}, {}
  for _, r in ipairs(rows) do
    if type(r[SM]) == "number" then
      local six = {}
      for _, n in ipairs(MAIN) do six[#six+1] = tonumber(r[at[n]]) or 0 end
      table.sort(six, function(a, b) return a > b end)
      xs[#xs+1], ys[#ys+1] = r[SM], (six[1] + six[2] + six[3]) / 3
    end
  end
  print(("\nfree check: spearman(skill moves, best-3 face stats) over %d players = %.3f")
    :format(#xs, spearman(xs, ys)))
end

---------------------------------------------------------------- 2. stratified labelling
local pools, take = {}, {}
for _, s in ipairs(levels) do pools[s] = ezr.shuffle(groups[s]); take[s] = 0 end
local chosen, left, progress = {}, BUDGET, true
while left > 0 and progress do
  progress = false
  for _, s in ipairs(levels) do
    if left > 0 and take[s] < #pools[s] then
      take[s] = take[s] + 1
      chosen[#chosen+1] = pools[s][take[s]]
      left, progress = left - 1, true
    end
  end
end

local xs, ys, by = {}, {}, {}
for _, i in ipairs(chosen) do
  local got = oracle.label(i - 1)
  local s, o = rows[i][SM], got["OVR+"]
  xs[#xs+1], ys[#ys+1] = s, o
  by[s] = by[s] or {}
  table.insert(by[s], o)
end
print(("\nlabelled %d players (spent=%d of %d)"):format(#chosen, oracle.spent(), BUDGET))

---------------------------------------------------------------- 3. compare
print("\nOVR+ by skill moves (labelled sample):")
print(("  %5s %4s %7s %7s %5s %5s"):format("stars", "n", "mean", "median", "min", "max"))
for _, s in ipairs(levels) do
  local t = by[s]
  if t and #t > 0 then
    local st = ezr.sorted(t)
    print(("  %5d %4d %7.2f %7s %5s %5s"):format(s, #t, mean(t),
      tostring(median(t)), tostring(st[1]), tostring(st[#st])))
  end
end

local rho = spearman(xs, ys)
local perm, hits = 2000, 0
for _ = 1, perm do
  if spearman(xs, ezr.shuffle(ys)) >= rho then hits = hits + 1 end
end
local p = (hits + 1) / (perm + 1)
print(("\nspearman(skill moves, OVR+) = %.3f   one-sided permutation p = %.4f"):format(rho, p))

local d = {}
for _, s in ipairs(levels) do
  if by[s] and #by[s] > 0 then d["stars" .. s] = by[s] end
end
local rk = ezr.ranks(d, true)
print("\nezr ranks (0 = best; tied levels share a rank):")
for _, s in ipairs(levels) do
  local k = "stars" .. s
  if rk.ranks[k] then print(("  %d stars: rank %d"):format(s, rk.ranks[k])) end
end

local low, high = {}, {}
for i = 1, #xs do
  if xs[i] <= 2 then low[#low+1] = ys[i] elseif xs[i] >= 4 then high[#high+1] = ys[i] end
end
local differ, up = false, false
if #low > 1 and #high > 1 then
  local ls, hs = ezr.sorted(low), ezr.sorted(high)
  differ = not ezr.same(ls, hs)
  up     = mean(high) > mean(low)
  print(("\nlow (1-2 stars): n=%d mean=%.2f   high (4-5 stars): n=%d mean=%.2f")
    :format(#low, mean(low), #high, mean(high)))
  print(("cohen=%.2f cliffs=%.2f ks=%.2f  -> %s"):format(
    ezr.cohen(ls, hs), ezr.cliffs(ls, hs), ezr.ks(ls, hs),
    differ and "different" or "same"))
end

---------------------------------------------------------------- 4. verdict
local yes = rho > 0 and p < 0.05 and differ and up
print(("\nanswer: %s -- %s"):format(yes and "YES" or "NO",
  yes and "more skill moves go with higher overall ratings"
       or "no reliable link between skill moves and overall rating"))
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
