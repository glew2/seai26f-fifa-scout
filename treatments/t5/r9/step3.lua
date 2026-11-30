-- step3.lua : "Do players with more skill moves really have higher ratings?"
-- Plan (at most 50 oracle labels):
--   1. Read the free "Skill moves" column for all 1,000 players and
--      group the players by it (1..5 stars).
--   2. Spend the 50 labels as evenly as possible across those groups.
--      Within each group, players are picked at random, so each group's
--      sample is fair and the rare groups are not starved.
--   3. On the labelled players:
--        a. show OVR per skill-move level (n, mean, median),
--        b. Spearman rank correlation between skill moves and OVR,
--           with a permutation test for its p-value,
--        c. compare low (1-2 stars) against high (4-5 stars) with
--           ezr's cohen / cliffs / ks tests ("same" = no real gap).
--   4. Verdict "yes" only if the correlation is positive and
--      significant (p < 0.05) and the high group beats the low group
--      by more than noise. Otherwise "no".
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local PERMS  = 5000

ezr.srand(ezr.the.seed)

-- 1. Load the data and find the Skill moves column.
local header, rows = nil, {}
for row in ezr.csv(PATH) do
  if not header then header = row else rows[#rows+1] = row end
end
local smAt
for at, name in ipairs(header) do
  if name == "Skill moves" then smAt = at end
end
assert(smAt, "no 'Skill moves' column")

local groups, levels = {}, {}
for j, r in ipairs(rows) do
  local v = r[smAt]
  if type(v) == "number" then
    if not groups[v] then groups[v] = {}; levels[#levels+1] = v end
    local g = groups[v]
    g[#g+1] = j - 1           -- 0-based row number
  end
end
table.sort(levels)

print("players per skill-move level (free column, all 1,000 rows):")
for _, v in ipairs(levels) do
  print(("  %d stars: %4d players"):format(v, #groups[v]))
end

-- 2. Share the budget across the levels as evenly as possible.
local quota, left = {}, BUDGET
for _, v in ipairs(levels) do quota[v] = 0 end
local progress = true
while left > 0 and progress do
  progress = false
  for _, v in ipairs(levels) do
    if left > 0 and quota[v] < #groups[v] then
      quota[v], left, progress = quota[v] + 1, left - 1, true
    end
  end
end

local sample = {}   -- list of {sm, ovr, row}
for _, v in ipairs(levels) do
  local pick = ezr.some(groups[v], quota[v])
  for _, i in ipairs(pick) do
    if oracle.spent() < BUDGET then
      local got = oracle.label(i)
      local ovr = got["OVR+"]
      if type(ovr) == "number" then
        sample[#sample+1] = {sm = v, ovr = ovr, row = i}
      end
    end
  end
end
print(("\nlabelled %d players (spent=%d)"):format(#sample, oracle.spent()))

-- 3a. OVR per level.
local function median(t)
  local s = ezr.sorted(t)
  local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2
end
local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0
end

local byLevel = {}
for _, p in ipairs(sample) do
  byLevel[p.sm] = byLevel[p.sm] or {}
  table.insert(byLevel[p.sm], p.ovr)
end
print("\nOVR by skill-move level (labelled players):")
print(("  %5s %4s %7s %7s %5s %5s"):format("stars","n","mean","median","min","max"))
for _, v in ipairs(levels) do
  local t = byLevel[v]
  if t and #t > 0 then
    local s = ezr.sorted(t)
    print(("  %5d %4d %7.2f %7.2f %5s %5s"):format(
      v, #t, mean(t), median(t), tostring(s[1]), tostring(s[#s])))
  end
end

-- 3b. Spearman correlation with a permutation test.
local function ranksOf(xs)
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
local function pearson(a, b)
  local n = #a
  local ma, mb = mean(a), mean(b)
  local sab, saa, sbb = 0, 0, 0
  for i = 1, n do
    local da, db = a[i] - ma, b[i] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db
  end
  if saa == 0 or sbb == 0 then return 0 end
  return sab / math.sqrt(saa * sbb)
end

local xs, ys = {}, {}
for i, p in ipairs(sample) do xs[i], ys[i] = p.sm, p.ovr end
local rx, ry = ranksOf(xs), ranksOf(ys)
local rho = pearson(rx, ry)

local hits = 0
for _ = 1, PERMS do
  local perm = ezr.shuffle(ry)
  if pearson(rx, perm) >= rho then hits = hits + 1 end
end
local p = (hits + 1) / (PERMS + 1)   -- one-sided: is rho really > 0?
print(("\nSpearman rho(skill moves, OVR) = %.3f, one-sided permutation p = %.4f")
      :format(rho, p))

-- 3c. Low (1-2 stars) vs high (4-5 stars), with ezr's stats.
local low, high = {}, {}
for _, pl in ipairs(sample) do
  if pl.sm <= 2 then low[#low+1] = pl.ovr end
  if pl.sm >= 4 then high[#high+1] = pl.ovr end
end
local gapReal, highBetter = false, false
if #low > 1 and #high > 1 then
  local ls, hs = ezr.sorted(low), ezr.sorted(high)
  local c  = ezr.cohen(ls, hs)
  local cl = ezr.cliffs(ls, hs)
  local k  = ezr.ks(ls, hs)
  gapReal    = not ezr.same(ls, hs)
  highBetter = median(high) > median(low) and mean(high) > mean(low)
  print(("\nlow (1-2 stars): n=%d mean=%.2f median=%.2f"):format(
    #low, mean(low), median(low)))
  print(("high (4-5 stars): n=%d mean=%.2f median=%.2f"):format(
    #high, mean(high), median(high)))
  print(("cohen d=%.2f  cliffs delta=%.2f  ks=%.2f  -> %s"):format(
    c, cl, k, gapReal and "a real difference" or "same (gap is noise)"))
end

-- 4. Verdict.
local yes = rho > 0 and p < 0.05 and gapReal and highBetter
print("\nAnswer: " .. (yes
  and "yes - players with more skill moves have clearly higher ratings."
  or  "no - the evidence does not show that more skill moves means a higher rating."))
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
