-- step3.lua : "Do players with more skill moves really have higher ratings?"
-- Plan: Skill moves is free to read, so group the 1,000 players by it.
-- Buy OVR+ for a stratified random sample (about equal labels per group,
-- capped at 50). Then compare the groups four ways:
--   1. group medians,
--   2. Spearman rank correlation, with a bootstrap confidence interval,
--   3. ezr's Scott-Knott-style ranks (cohen + cliffs + ks must all agree),
--   4. a direct low (1-2) vs high (4-5) skill-moves test.
-- The verdict is "yes" only if the trend is positive AND not noise.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

-- 1. load (free columns only; goals are "?") ---------------------------
local names, rows = nil, {}
for r in ezr.csv(FILE) do
  if not names then names = r else rows[#rows+1] = r end end

local function colAt(nm)
  for j, s in ipairs(names) do if s == nm then return j end end
  error("no column " .. nm) end
local SM, DRI = colAt"Skill moves", colAt"DRI"

-- 2. group rows by skill moves ----------------------------------------
local groups, gkeys = {}, {}
for i, r in ipairs(rows) do
  local v = r[SM]
  if type(v) == "number" then
    if not groups[v] then groups[v] = {}; gkeys[#gkeys+1] = v end
    local g = groups[v]; g[#g+1] = i - 1 end end   -- 0-based oracle ids
table.sort(gkeys)

print(("loaded %d players"):format(#rows))
print("players per skill-moves level (free to read):")
for _, k in ipairs(gkeys) do
  local s = 0
  for _, i in ipairs(groups[k]) do s = s + rows[i+1][DRI] end
  print(("  %d stars: %4d players   mean DRI %.1f"):format(
    k, #groups[k], s / #groups[k])) end

-- 3. stratified allocation: equal share per level, leftovers recycled --
local alloc, left = {}, BUDGET
for _, k in ipairs(gkeys) do alloc[k] = 0 end
while left > 0 do
  local open = {}
  for _, k in ipairs(gkeys) do
    if alloc[k] < #groups[k] then open[#open+1] = k end end
  if #open == 0 then break end
  local share = math.max(1, math.floor(left / #open))
  for _, k in ipairs(open) do
    if left <= 0 then break end
    local add = math.min(share, #groups[k] - alloc[k], left)
    alloc[k], left = alloc[k] + add, left - add end end

-- 4. buy labels --------------------------------------------------------
local byLevel, xs, ys = {}, {}, {}
for _, k in ipairs(gkeys) do
  byLevel[k] = {}
  for _, i in ipairs(ezr.some(groups[k], alloc[k])) do
    if oracle.spent() >= BUDGET then break end
    local ovr = oracle.label(i)["OVR+"]
    if type(ovr) == "number" then
      local t = byLevel[k]; t[#t+1] = ovr
      xs[#xs+1], ys[#ys+1] = k, ovr end end end
print(("\nlabels spent: %d / %d"):format(oracle.spent(), BUDGET))

-- 5a. group summaries ----------------------------------------------------
local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n == 0 then return nil end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2 end

print("\nOVR+ by skill-moves level (labelled sample):")
print(("  %5s %4s %7s %7s %5s %5s"):format("stars","n","median","mean","min","max"))
for _, k in ipairs(gkeys) do
  local t = byLevel[k]
  if #t > 0 then
    local s = ezr.sorted(t)
    local m = ezr.adds(t).mu
    print(("  %5d %4d %7.1f %7.1f %5d %5d"):format(
      k, #t, median(t), m, s[1], s[#s])) end end

-- 5b. Spearman rank correlation + bootstrap ---------------------------
local function rankOf(v)
  local idx = {}
  for i = 1, #v do idx[i] = i end
  table.sort(idx, function(a, b) return v[a] < v[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and v[idx[j+1]] == v[idx[i]] do j = j + 1 end
    local avg = (i + j) / 2
    for q = i, j do r[idx[q]] = avg end
    i = j + 1 end
  return r end

local function pearson(a, b)
  local n = #a
  if n < 3 then return 0 end
  local ma, mb = 0, 0
  for i = 1, n do ma, mb = ma + a[i], mb + b[i] end
  ma, mb = ma / n, mb / n
  local sab, saa, sbb = 0, 0, 0
  for i = 1, n do
    sab = sab + (a[i]-ma)*(b[i]-mb)
    saa = saa + (a[i]-ma)^2
    sbb = sbb + (b[i]-mb)^2 end
  if saa == 0 or sbb == 0 then return 0 end
  return sab / math.sqrt(saa * sbb) end

local function spearman(a, b) return pearson(rankOf(a), rankOf(b)) end

local rho = spearman(xs, ys)
local boots = {}
for b = 1, 1000 do
  local bx, by = {}, {}
  for _ = 1, #xs do
    local j = ezr.rand(#xs); bx[#bx+1], by[#by+1] = xs[j], ys[j] end
  boots[#boots+1] = spearman(bx, by) end
table.sort(boots)
local lo95, hi95 = boots[26], boots[975]
print(("\nSpearman rho(skill moves, OVR+) = %.2f   95%% bootstrap CI [%.2f, %.2f]")
  :format(rho, lo95, hi95))

-- 5c. ezr statistical ranks (higher OVR = better) ----------------------
local d = {}
for _, k in ipairs(gkeys) do
  if #byLevel[k] >= 3 then d[k .. " stars"] = byLevel[k] end end
local rk = ezr.ranks(d, true)
print("\nezr ranks (0 = best; same rank = statistically indistinguishable):")
for _, k in ipairs(ezr.keys(rk.ranks)) do
  print(("  %-8s rank %d"):format(k, rk.ranks[k])) end

-- 5d. low vs high ---------------------------------------------------------
local low, high = {}, {}
for _, k in ipairs(gkeys) do
  for _, y in ipairs(byLevel[k]) do
    if k <= 2 then low[#low+1] = y elseif k >= 4 then high[#high+1] = y end end end
local differ, mLow, mHigh = false, median(low), median(high)
if #low >= 3 and #high >= 3 then
  local sl, sh = ezr.sorted(low), ezr.sorted(high)
  differ = not ezr.same(sl, sh)
  print(("\nlow (1-2 stars): n=%d median %.1f | high (4-5 stars): n=%d median %.1f")
    :format(#low, mLow, #high, mHigh))
  print(("  cohen d=%.2f  cliffs=%.2f  ks=%.2f  -> %s"):format(
    ezr.cohen(sl, sh), ezr.cliffs(sl, sh), ezr.ks(sl, sh),
    differ and "a real difference" or "could be noise"))
end

-- 6. verdict -----------------------------------------------------------
local yes = rho > 0 and lo95 > 0 and differ and
            mLow and mHigh and mHigh > mLow
print(("\nAnswer: %s"):format(yes
  and "YES - players with more skill moves have reliably higher ratings."
  or  "NO - the sample shows no reliable rise in rating with skill moves."))
print(yes and '{"verdict": "yes"}' or '{"verdict": "no"}')
