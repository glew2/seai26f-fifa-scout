-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Plan (budget: at most 50 labels):
--   1. "Skill moves" is a free column, so group all 1,000 players by it.
--   2. Spend the budget STRATIFIED across the skill-move levels (round-robin,
--      random within each level). Rare levels then get as many labels as
--      common ones, so every level's mean OVR is estimated fairly.
--   3. Test the trend:
--        a. Spearman rank correlation (skill moves vs OVR+), with a
--           permutation test for its p-value;
--        b. low (1-2 stars) vs high (4-5 stars) groups, using ezr's
--           cohen/cliffs/ks "same" test;
--        c. ezr.ranks over the levels;
--        d. robustness: repeat (a) without goalkeepers. Most keepers have
--           1 skill-move star but can still have high ratings.
--   4. Verdict "yes" if the correlation is positive and significant
--      (p<0.05) AND the high group's median OVR beats the low group's.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local PERMS  = 3000

ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(PATH))
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local SM = at["Skill moves"]
local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}

local function isKeeper(r)
  local s, n = 0, 0
  for _, nm in ipairs(GK) do
    local v = r[at[nm]]
    if type(v) == "number" then s, n = s + v, n + 1 end
  end
  return n > 0 and s / n >= 60
end

--------------------------------------------------------------------------
-- 1. group the pool by skill moves (free column)
--------------------------------------------------------------------------
local groups, levels = {}, {}
for j, r in ipairs(tbl.rows) do
  local v = r[SM]
  if type(v) == "number" then
    if not groups[v] then groups[v] = {}; levels[#levels+1] = v end
    table.insert(groups[v], j - 1)
  end
end
table.sort(levels)
print("pool sizes by skill moves (free column):")
for _, v in ipairs(levels) do
  print(("  %d stars: %4d players"):format(v, #groups[v]))
end

--------------------------------------------------------------------------
-- 2. stratified labelling, round-robin over levels
--------------------------------------------------------------------------
local pools, ptr = {}, {}
for _, v in ipairs(levels) do pools[v] = ezr.shuffle(groups[v]); ptr[v] = 0 end

local xs, ys, ages, keeper = {}, {}, {}, {}
local progress = true
while oracle.spent() < BUDGET and progress do
  progress = false
  for _, v in ipairs(levels) do
    if oracle.spent() >= BUDGET then break end
    if ptr[v] < #pools[v] then
      ptr[v] = ptr[v] + 1
      local i = pools[v][ptr[v]]
      local l = oracle.label(i)
      xs[#xs+1], ys[#ys+1], ages[#ages+1] = v, l["OVR+"], l["Age-"]
      keeper[#keeper+1] = isKeeper(tbl.rows[i + 1])
      progress = true
    end
  end
end
print(("\nlabelled %d players (spent %d of %d)"):format(#xs, oracle.spent(), BUDGET))

--------------------------------------------------------------------------
-- per-level summary
--------------------------------------------------------------------------
local function median(t)
  local s = ezr.sorted(t); return s[math.floor(#s / 2) + 1] end

local byLevel = {}
for k = 1, #xs do
  byLevel[xs[k]] = byLevel[xs[k]] or {}
  table.insert(byLevel[xs[k]], ys[k])
end
print("\nOVR+ by skill moves (labelled sample):")
print(("  %6s %4s %7s %7s %6s %6s"):format("stars", "n", "meanOVR", "median", "min", "max"))
for _, v in ipairs(levels) do
  local t = byLevel[v]
  if t then
    local s = ezr.sorted(t)
    print(("  %6d %4d %7.1f %7s %6s %6s"):format(v, #t, ezr.adds(t).mu,
      ezr.show(median(t)), ezr.show(s[1]), ezr.show(s[#s])))
  end
end

--------------------------------------------------------------------------
-- 3a. Spearman correlation + permutation test
--------------------------------------------------------------------------
local function rankify(t)
  local idx = {}
  for k = 1, #t do idx[k] = k end
  table.sort(idx, function(a, b) return t[a] < t[b] end)
  local r, k = {}, 1
  while k <= #idx do
    local j = k
    while j < #idx and t[idx[j+1]] == t[idx[k]] do j = j + 1 end
    local avg = (k + j) / 2
    for m = k, j do r[idx[m]] = avg end
    k = j + 1
  end
  return r
end

local function pearson(a, b)
  local n = #a
  local ma, mb = 0, 0
  for k = 1, n do ma, mb = ma + a[k], mb + b[k] end
  ma, mb = ma / n, mb / n
  local sab, saa, sbb = 0, 0, 0
  for k = 1, n do
    local da, db = a[k] - ma, b[k] - mb
    sab, saa, sbb = sab + da * db, saa + da * da, sbb + db * db
  end
  return sab / math.sqrt(saa * sbb + 1e-32)
end

local function spearman(a, b)
  local rb = rankify(b)
  local rho = pearson(rankify(a), rb)
  local ra = rankify(a)
  local hits = 0
  for _ = 1, PERMS do
    local p = pearson(ra, ezr.shuffle(rb))
    if math.abs(p) >= math.abs(rho) - 1e-12 then hits = hits + 1 end
  end
  return rho, (hits + 1) / (PERMS + 1)
end

local rho, pval = spearman(xs, ys)
print(("\nSpearman rho(skill moves, OVR+) = %.3f   permutation p = %.4f  (n=%d)")
      :format(rho, pval, #xs))

--------------------------------------------------------------------------
-- 3b. low (1-2 stars) vs high (4-5 stars)
--------------------------------------------------------------------------
local lo, hi = {}, {}
for k = 1, #xs do
  if xs[k] <= 2 then lo[#lo+1] = ys[k] elseif xs[k] >= 4 then hi[#hi+1] = ys[k] end
end
local loMed, hiMed, differ = nil, nil, false
if #lo > 0 and #hi > 0 then
  local sl, sh = ezr.sorted(lo), ezr.sorted(hi)
  loMed, hiMed = median(lo), median(hi)
  differ = not ezr.same(sl, sh)
  print(("\nlow (1-2 stars): n=%d median OVR %s mean %.1f"):format(#lo, ezr.show(loMed), ezr.adds(lo).mu))
  print(("high (4-5 stars): n=%d median OVR %s mean %.1f"):format(#hi, ezr.show(hiMed), ezr.adds(hi).mu))
  print(("cohen d=%.2f  cliffs delta=%.2f  ks=%.2f  -> %s")
        :format(ezr.cohen(sl, sh), ezr.cliffs(sl, sh), ezr.ks(sl, sh),
                differ and "groups DIFFER" or "groups statistically the same"))
end

--------------------------------------------------------------------------
-- 3c. ezr ranks across levels (rank 0 = highest OVR)
--------------------------------------------------------------------------
local d = {}
for v, t in pairs(byLevel) do d[("%d-stars"):format(v)] = t end
local rk = ezr.ranks(d, true)
print("\nezr ranks of levels (0 = best OVR, ties share a rank):")
for _, k in ipairs(ezr.keys(rk.ranks)) do
  print(("  %-8s rank %d"):format(k, rk.ranks[k]))
end

--------------------------------------------------------------------------
-- 3d. robustness: outfield players only
--------------------------------------------------------------------------
local ox, oy = {}, {}
for k = 1, #xs do
  if not keeper[k] then ox[#ox+1], oy[#oy+1] = xs[k], ys[k] end
end
if #ox >= 5 then
  local r2, p2 = spearman(ox, oy)
  print(("\noutfield only: Spearman rho = %.3f  p = %.4f  (n=%d)"):format(r2, p2, #ox))
end

-- context: how skill moves relates to free stats on all 1,000 players
local smAll, driAll = {}, {}
for _, r in ipairs(tbl.rows) do
  if type(r[SM]) == "number" and type(r[at.DRI]) == "number" then
    smAll[#smAll+1], driAll[#driAll+1] = r[SM], r[at.DRI]
  end
end
print(("context (free, all players): Spearman rho(skill moves, DRI) = %.3f")
      :format(pearson(rankify(smAll), rankify(driAll))))

--------------------------------------------------------------------------
-- 4. verdict
--------------------------------------------------------------------------
local yes = rho > 0 and pval < 0.05 and (hiMed == nil or hiMed > loMed)
print(("\nAnswer: %s. %s"):format(yes and "YES" or "NO",
  yes and "More skill moves goes with higher OVR in this sample."
       or "No reliable link between skill moves and OVR in this sample."))
print(('{"verdict": "%s"}'):format(yes and "yes" or "no"))
