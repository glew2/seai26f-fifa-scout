-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- 1. Skill moves is a free column, so group the 1,000 players by it.
-- 2. Spend the 50 labels round-robin across the skill-move levels.
--    Players are picked at random within each level, so every
--    level gets a fair, unbiased sample.
-- 3. Compare OVR across the levels in three ways:
--    a. median and mean OVR per level;
--    b. Spearman rank correlation, with a bootstrap 95% interval;
--    c. ezr's `same` test (cohen + cliffs + ks), low (1-2) vs high (4-5).
-- 4. Verdict "yes" only if the correlation is reliably positive,
--    the high group is not statistically the same as the low group,
--    and the high group's median is higher.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local BOOTS  = 1000

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------
local src    = ezr.csv(PATH)
local header = src()
local pool   = {}
for row in src do pool[#pool + 1] = row end
local colAt = {}
for j, name in ipairs(header) do colAt[name] = j end
local SM = colAt["Skill moves"]
print(("pool: %d players"):format(#pool))

local function num(v) return type(v) == "number" end

local function isGK(r)
  local a, b = r[colAt["GK Diving"]], r[colAt["PAC"]]
  local c, d = r[colAt["GK Handling"]], r[colAt["SHO"]]
  return num(a) and num(b) and num(c) and num(d)
         and math.abs(a - b) < 1e-9 and math.abs(c - d) < 1e-9
end

-- group by skill moves (free column) ------------------------------
local groups, levels = {}, {}
for i, r in ipairs(pool) do
  local s = r[SM]
  if num(s) then
    if not groups[s] then groups[s] = {}; levels[#levels + 1] = s end
    groups[s][#groups[s] + 1] = i
  end
end
table.sort(levels)
print("players per skill-move level (free column):")
for _, s in ipairs(levels) do
  print(("  %d stars: %4d players"):format(s, #groups[s]))
end

-- stratified random labelling ---------------------------------------
local queues = {}
for _, s in ipairs(levels) do queues[s] = ezr.shuffle(groups[s]) end
local labelled = {}   -- {sm=, ovr=, gk=, id=}
local progress = true
while oracle.spent() < BUDGET and progress do
  progress = false
  for _, s in ipairs(levels) do
    if oracle.spent() >= BUDGET then break end
    local q = queues[s]
    if #q > 0 then
      local i = table.remove(q)
      local g = oracle.label(i - 1)
      labelled[#labelled + 1] = {sm = s, ovr = g["OVR+"],
                                 gk = isGK(pool[i]), id = i - 1}
      progress = true
    end
  end
end
print(("\nlabelled %d players, spent %d of %d"):format(
  #labelled, oracle.spent(), BUDGET))

-- per-level summary ------------------------------------------------
local function median(t)
  local s = ezr.sorted(t)
  if #s == 0 then return 0 end
  if #s % 2 == 1 then return s[(#s + 1) / 2] end
  return (s[#s / 2] + s[#s / 2 + 1]) / 2
end

print("\nOVR by skill moves:")
print(("  %5s %3s %7s %7s %6s"):format("stars", "n", "median", "mean", "sd"))
local byLevel = {}
for _, l in ipairs(labelled) do
  byLevel[l.sm] = byLevel[l.sm] or {}
  table.insert(byLevel[l.sm], l.ovr)
end
for _, s in ipairs(levels) do
  local t = byLevel[s] or {}
  local n = ezr.adds(t)
  print(("  %5d %3d %7.1f %7.1f %6.1f"):format(
    s, #t, median(t), n.mu, n:div()))
end

-- spearman with bootstrap -------------------------------------------
local function rankOf(xs)
  local idx = {}
  for i = 1, #xs do idx[i] = i end
  table.sort(idx, function(a, b) return xs[a] < xs[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and xs[idx[j + 1]] == xs[idx[i]] do j = j + 1 end
    local avg = (i + j) / 2
    for k = i, j do r[idx[k]] = avg end
    i = j + 1
  end
  return r
end

local function pearson(a, b)
  local n = #a
  local ma, mb = 0, 0
  for i = 1, n do ma = ma + a[i]; mb = mb + b[i] end
  ma, mb = ma / n, mb / n
  local sab, saa, sbb = 0, 0, 0
  for i = 1, n do
    local da, db = a[i] - ma, b[i] - mb
    sab, saa, sbb = sab + da * db, saa + da * da, sbb + db * db
  end
  if saa == 0 or sbb == 0 then return 0 end
  return sab / math.sqrt(saa * sbb)
end

local function spearman(list)
  local xs, ys = {}, {}
  for i, l in ipairs(list) do xs[i], ys[i] = l.sm, l.ovr end
  return pearson(rankOf(xs), rankOf(ys))
end

local function bootCI(list)
  local rhos = {}
  for b = 1, BOOTS do
    local s = {}
    for k = 1, #list do s[k] = list[ezr.rand(#list)] end
    rhos[b] = spearman(s)
  end
  table.sort(rhos)
  return rhos[math.floor(0.025 * BOOTS) + 1], rhos[math.floor(0.975 * BOOTS)]
end

local rho = spearman(labelled)
local lo, hi = bootCI(labelled)
print(("\nSpearman rho (skill moves vs OVR), all labelled: %.3f  95%% CI [%.3f, %.3f]"):format(
  rho, lo, hi))

local outfield = {}
for _, l in ipairs(labelled) do if not l.gk then outfield[#outfield + 1] = l end end
local orho, olo, ohi = 0, 0, 0
if #outfield >= 5 then
  orho = spearman(outfield)
  olo, ohi = bootCI(outfield)
  print(("Spearman rho, outfield only (n=%d):            %.3f  95%% CI [%.3f, %.3f]"):format(
    #outfield, orho, olo, ohi))
end

-- low vs high groups with ezr's stats ---------------------------------
local low, high = {}, {}
for _, l in ipairs(labelled) do
  if l.sm <= 2 then low[#low + 1] = l.ovr end
  if l.sm >= 4 then high[#high + 1] = l.ovr end
end
local lowS, highS = ezr.sorted(low), ezr.sorted(high)
local differ, mlow, mhigh = false, 0, 0
if #low > 1 and #high > 1 then
  mlow, mhigh = median(low), median(high)
  local c  = ezr.cohen(lowS, highS)
  local cl = ezr.cliffs(lowS, highS)
  local k  = ezr.ks(lowS, highS)
  differ = not ezr.same(lowS, highS)
  print(("\nlow (1-2 stars, n=%d) median OVR %.1f vs high (4-5 stars, n=%d) median OVR %.1f"):format(
    #low, mlow, #high, mhigh))
  print(("  cohen d %.2f, cliffs delta %.2f, ks %.2f -> %s"):format(
    c, cl, k, differ and "statistically different" or "statistically the same"))
end

-- verdict -----------------------------------------------------------
local yes = lo > 0 and differ and mhigh > mlow
print(("\nanswer: %s -- %s"):format(yes and "YES" or "NO",
  yes and "players with more skill moves do have higher ratings"
       or "no reliable evidence that more skill moves means higher ratings"))
print(("labels spent: %d"):format(oracle.spent()))
print(('{"verdict": "%s"}'):format(yes and "yes" or "no"))
