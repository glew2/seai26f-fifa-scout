-- step3.lua : "Do players with more skill moves really have higher ratings?"
-- Strategy:
--   1) Skill moves is a free column, so we can group all 1000 players by
--      their skill-moves level (1..5) without spending any labels.
--   2) We spend the 50 labels stratified by level, round-robin across the
--      levels and at random within each level. Every level gets a fair
--      sample, so the comparison is not swamped by the most common level.
--   3) We compare OVR+ across levels three ways:
--        - medians and means for each level,
--        - Spearman rank correlation (skill moves vs OVR), with a bootstrap,
--        - low (1-2 stars) vs high (4-5 stars), using ezr's same() test
--          (cohen + cliffs + ks) and ezr's ranks().
--   4) Verdict "yes" if the high group has the higher median OVR and
--      ezr says the two groups are NOT the same.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(PATH)
local header = src()
local rows   = {}
for r in src do rows[#rows+1] = r end

local at = {}
for j, name in ipairs(header) do at[name] = j end
local SM = at["Skill moves"]
assert(SM, "no 'Skill moves' column")

---------------------------------------------------------------- group (free)
local groups, levels = {}, {}
for i, r in ipairs(rows) do
  local v = r[SM]
  if type(v) == "number" then
    if not groups[v] then groups[v] = {}; levels[#levels+1] = v end
    table.insert(groups[v], i - 1)            -- 0-based row number
  end
end
table.sort(levels)

local function mean(t)
  local s = 0; for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0 end
local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2 end

print("Free look (no labels): players and mean face stats per skill-moves level")
print(("%6s %6s %6s %6s %6s"):format("stars", "n", "DRI", "SHO", "PAS"))
for _, lv in ipairs(levels) do
  local d, s, p = {}, {}, {}
  for _, i in ipairs(groups[lv]) do
    local r = rows[i+1]
    if type(r[at.DRI]) == "number" then d[#d+1] = r[at.DRI] end
    if type(r[at.SHO]) == "number" then s[#s+1] = r[at.SHO] end
    if type(r[at.PAS]) == "number" then p[#p+1] = r[at.PAS] end
  end
  print(("%6d %6d %6.1f %6.1f %6.1f"):format(lv, #groups[lv],
        mean(d), mean(s), mean(p)))
end

---------------------------------------------------------------- label (stratified)
local queues = {}
for _, lv in ipairs(levels) do queues[lv] = ezr.shuffle(groups[lv]) end

local chosen = {}       -- list of {row=, lv=}
local pos = {}
for _, lv in ipairs(levels) do pos[lv] = 0 end
local progress = true
while #chosen < BUDGET and progress do
  progress = false
  for _, lv in ipairs(levels) do
    if #chosen < BUDGET and pos[lv] < #queues[lv] then
      pos[lv] = pos[lv] + 1
      chosen[#chosen+1] = {row = queues[lv][pos[lv]], lv = lv}
      progress = true
    end
  end
end

local byLevel, xs, ys = {}, {}, {}
for _, c in ipairs(chosen) do
  local g = oracle.label(c.row)
  c.ovr = g["OVR+"]
  byLevel[c.lv] = byLevel[c.lv] or {}
  table.insert(byLevel[c.lv], c.ovr)
  xs[#xs+1], ys[#ys+1] = c.lv, c.ovr
end
print(("\nlabels spent: %d"):format(oracle.spent()))

print("\nOVR+ of labelled players per skill-moves level")
print(("%6s %4s %7s %7s %5s %5s"):format("stars","n","median","mean","min","max"))
for _, lv in ipairs(levels) do
  local t = byLevel[lv] or {}
  if #t > 0 then
    local s = ezr.sorted(t)
    print(("%6d %4d %7.1f %7.1f %5s %5s"):format(lv, #t, median(t), mean(t),
          ezr.show(s[1]), ezr.show(s[#s])))
  end
end

---------------------------------------------------------------- spearman
local function ranksOf(t)
  local idx = {}
  for j = 1, #t do idx[j] = j end
  table.sort(idx, function(a, b)
    if t[a] == t[b] then return a < b end
    return t[a] < t[b] end)
  local rk, j = {}, 1
  while j <= #idx do
    local k = j
    while k < #idx and t[idx[k+1]] == t[idx[j]] do k = k + 1 end
    local avg = (j + k) / 2
    for m = j, k do rk[idx[m]] = avg end
    j = k + 1
  end
  return rk end

local function pearson(a, b)
  local ma, mb = mean(a), mean(b)
  local sab, saa, sbb = 0, 0, 0
  for j = 1, #a do
    local da, db = a[j] - ma, b[j] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db
  end
  if saa == 0 or sbb == 0 then return 0 end
  return sab / math.sqrt(saa * sbb) end

local function spearman(a, b) return pearson(ranksOf(a), ranksOf(b)) end

local rho = spearman(xs, ys)
local B, pos_n, boots = 1000, 0, {}
for b = 1, B do
  local bx, by = {}, {}
  for j = 1, #xs do
    local k = ezr.rand(#xs)
    bx[j], by[j] = xs[k], ys[k]
  end
  local r = spearman(bx, by)
  boots[#boots+1] = r
  if r > 0 then pos_n = pos_n + 1 end
end
boots = ezr.sorted(boots)
local lo95 = boots[math.max(1, math.floor(0.025 * B))]
local hi95 = boots[math.min(B, math.floor(0.975 * B))]
print(("\nSpearman rho(skill moves, OVR+) = %.3f   bootstrap 95%% CI [%.3f, %.3f]")
      :format(rho, lo95, hi95))
print(("bootstrap: rho > 0 in %.1f%% of %d resamples"):format(100*pos_n/B, B))

---------------------------------------------------------------- low vs high
local low, high = {}, {}
for _, c in ipairs(chosen) do
  if c.lv <= 2 then low[#low+1] = c.ovr
  elseif c.lv >= 4 then high[#high+1] = c.ovr end
end
local lowName, highName = "1-2 stars", "4-5 stars"
if #low == 0 or #high == 0 then         -- fallback: split at median level
  low, high = {}, {}
  local mid = levels[math.floor((#levels + 1) / 2)]
  for _, c in ipairs(chosen) do
    if c.lv <= mid then low[#low+1] = c.ovr else high[#high+1] = c.ovr end
  end
  lowName, highName = "<= "..mid.." stars", "> "..mid.." stars"
end

local ls, hs = ezr.sorted(low), ezr.sorted(high)
local isSame, cl, co = true, 0, 0
if #ls > 1 and #hs > 1 then
  isSame = ezr.same(ls, hs)
  cl = ezr.cliffs(hs, ls)
  co = ezr.cohen(hs, ls)
end
local mLow, mHigh = median(low), median(high)
print(("\n%-10s n=%2d median OVR=%5.1f mean=%5.1f"):format(lowName, #low, mLow, mean(low)))
print(("%-10s n=%2d median OVR=%5.1f mean=%5.1f"):format(highName, #high, mHigh, mean(high)))
print(("cohen d=%.2f  cliffs delta=%.2f  ezr.same=%s")
      :format(co, cl, tostring(isSame)))

local d = {}
for _, lv in ipairs(levels) do
  if byLevel[lv] and #byLevel[lv] > 0 then d["stars" .. lv] = byLevel[lv] end
end
local rk = ezr.ranks(d, true)
print("\nezr ranks of OVR+ by level (0 = best; ties share a rank):")
for _, k in ipairs(ezr.keys(rk.ranks)) do
  print(("  %-7s rank %d  median %5.1f"):format(k, rk.ranks[k], median(d[k])))
end

---------------------------------------------------------------- verdict
local yes = (mHigh > mLow) and (not isSame)
print("\nAnswer: " .. (yes
  and "YES - players with more skill moves have clearly higher OVR+ ratings."
  or  "NO - more skill moves does not reliably mean a higher OVR+ rating."))
print("(Caveat: this is association, not cause; e.g. goalkeepers and defenders"
   .. " tend to have few skill moves.)")
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
