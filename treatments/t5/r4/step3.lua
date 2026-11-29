-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Skill moves is a free column; OVR+ costs a label. We spend at most 50
-- labels on a STRATIFIED RANDOM sample: equal shares per skill-moves
-- level, random within each level, so every level's mean is unbiased.
-- Then we test the link three ways:
--   1. mean/median OVR per skill-moves level,
--   2. Spearman rank correlation, with a permutation p-value,
--   3. low (1-2 stars) vs high (4-5 stars) players, using ezr's
--      cohen + cliffs + ks "same" test.
-- Verdict "yes" if the correlation is positive and significant
-- (p < 0.05) and the high group is not "same" as the low group.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local PERMS  = 5000

ezr.srand(ezr.the.seed)

-- load rows (row index 0-based)
local header, rows = nil, {}
for r in ezr.csv(PATH) do
  if not header then header = r else rows[#rows+1] = r end end
local SM
for j, name in ipairs(header) do
  if name == "Skill moves" then SM = j end end
assert(SM, "no 'Skill moves' column")
print(("loaded %d players"):format(#rows))

-- group rows by skill-moves level (free to read)
local groups, levels = {}, {}
for i, r in ipairs(rows) do
  local s = r[SM]
  if type(s) == "number" then
    if not groups[s] then groups[s] = {}; levels[#levels+1] = s end
    local g = groups[s]; g[#g+1] = i - 1 end end
table.sort(levels)
print("\nplayers per skill-moves level (whole file, free column):")
for _, s in ipairs(levels) do
  print(("  %d stars: %4d players"):format(s, #groups[s])) end

-- 1. stratified random sample: round-robin over shuffled levels
local pools = {}
for _, s in ipairs(levels) do pools[s] = ezr.shuffle(groups[s]) end
local picked = {} -- list of {row, level}
local at = {}
for _, s in ipairs(levels) do at[s] = 0 end
local progress = true
while #picked < BUDGET and progress do
  progress = false
  for _, s in ipairs(levels) do
    if #picked < BUDGET and at[s] < #pools[s] then
      at[s] = at[s] + 1
      picked[#picked+1] = {pools[s][at[s]], s}
      progress = true end end end

-- 2. buy the labels
local X, Y, byLevel = {}, {}, {}
for _, p in ipairs(picked) do
  local ovr = oracle.label(p[1])["OVR+"]
  if type(ovr) == "number" then
    X[#X+1], Y[#Y+1] = p[2], ovr
    byLevel[p[2]] = byLevel[p[2]] or {}
    table.insert(byLevel[p[2]], ovr) end end
assert(oracle.spent() <= BUDGET, "over budget")
print(("\nlabels spent: %d"):format(oracle.spent()))

local function median(t)
  local s = ezr.sorted(t); return s[math.floor(#s/2) + 1] end

print("\nOVR by skill-moves level (labelled sample):")
print(("  %6s %4s %7s %7s %6s"):format("stars", "n", "mean", "median", "sd"))
for _, s in ipairs(levels) do
  local t = byLevel[s]
  if t and #t > 0 then
    local n = ezr.adds(t)
    print(("  %6d %4d %7.1f %7.1f %6.1f"):format(
      s, #t, n.mu, median(t), n:div())) end end

-- 3. Spearman rank correlation (average ranks for ties)
local function ranks(v)
  local idx = {}
  for i = 1, #v do idx[i] = i end
  table.sort(idx, function(a, b) return v[a] < v[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and v[idx[j+1]] == v[idx[i]] do j = j + 1 end
    local avg = (i + j) / 2
    for k = i, j do r[idx[k]] = avg end
    i = j + 1 end
  return r end

local function pearson(a, b)
  local n = #a
  local ma, mb = 0, 0
  for i = 1, n do ma, mb = ma + a[i], mb + b[i] end
  ma, mb = ma / n, mb / n
  local sab, saa, sbb = 0, 0, 0
  for i = 1, n do
    local da, db = a[i] - ma, b[i] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db end
  return sab / (math.sqrt(saa * sbb) + 1e-32) end

local RX, RY = ranks(X), ranks(Y)
local rho = pearson(RX, RY)
local hits = 0
for _ = 1, PERMS do
  local perm = ezr.shuffle(RY)
  if pearson(RX, perm) >= rho then hits = hits + 1 end end
local p = (hits + 1) / (PERMS + 1)
print(("\nSpearman rho(skill moves, OVR) = %.3f, one-sided permutation p = %.4f")
  :format(rho, p))

-- 4. low (<=2 stars) vs high (>=4 stars)
local lo, hi = {}, {}
for i = 1, #X do
  if X[i] <= 2 then lo[#lo+1] = Y[i]
  elseif X[i] >= 4 then hi[#hi+1] = Y[i] end end
local differ, higher = false, false
if #lo > 1 and #hi > 1 then
  local ls, hs = ezr.sorted(lo), ezr.sorted(hi)
  local ln, hn = ezr.adds(lo), ezr.adds(hi)
  higher = hn.mu > ln.mu
  differ = not ezr.same(ls, hs)
  print(("\n1-2 stars: n=%d mean OVR %.1f | 4-5 stars: n=%d mean OVR %.1f")
    :format(#lo, ln.mu, #hi, hn.mu))
  print(("  cohen d %.2f, cliffs delta %.2f, ks %.2f -> %s")
    :format(ezr.cohen(ls, hs), ezr.cliffs(ls, hs), ezr.ks(ls, hs),
            differ and "different" or "statistically the same"))
else
  print("\nnot enough players in the low or high groups to compare")
end

local yes = rho > 0 and p < 0.05 and differ and higher
print(("\nAnswer: %s"):format(yes
  and "YES - players with more skill moves do tend to have higher ratings."
  or  "NO - the sample shows no reliable rise in rating with skill moves."))
print(("(based on %d labelled players, stratified by skill moves)"):format(#Y))
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
