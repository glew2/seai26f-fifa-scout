-- step5.lua : "Why are the low-rated players low-rated?"
-- Plan:
--   1. Only the free columns can be read for nothing, so pick whom to label
--      with k-means++ seeding over all standardized free columns. That gives
--      a spread-out sample, including plenty of weak players.
--   2. Buy OVR+ (and Age-) for those 50 players.
--   3. Split the labelled players into "low-rated" (bottom third by OVR+)
--      and "the rest". For every free column, measure how far the low group
--      falls short of the rest:
--        blame = (mean rest - mean low) / pooled sd   (Cohen's d, signed)
--      Positive blame means the low-rated players lack that stat.
--      As support, also report Spearman rho(column, OVR+) and Cliff's delta.
--   4. Bootstrap the labelled sample to check that the top-3 blamed stats
--      are stable, not luck.
--   5. Grow an ezr tree that predicts OVR+ from the free columns. This shows
--      which stats split the weak players off from the rest.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local BOOTS  = 300

ezr.srand(ezr.the.seed)

-- 1. load ---------------------------------------------------------------
local names, pool = nil, {}
for r in ezr.csv(FILE) do
  if not names then names = r else pool[#pool+1] = r end end

local function colAt(nm)
  for j, s in ipairs(names) do if s == nm then return j end end
  error("no column " .. nm) end
local OVR, AGE = colAt"OVR+", colAt"Age-"

local XN, XJ = {}, {}          -- free column names and positions
for j, s in ipairs(names) do
  if not s:find"[+-]$" then XN[#XN+1], XJ[#XJ+1] = s, j end end
local D = #XN

-- impute any "?" in a free column with that column's mean
local mean = {}
for d = 1, D do
  local s, n = 0, 0
  for _, r in ipairs(pool) do
    local v = r[XJ[d]]
    if type(v) == "number" then s, n = s + v, n + 1 end end
  mean[d] = n > 0 and s / n or 0 end
local function val(r, d)
  local v = r[XJ[d]]
  if type(v) ~= "number" then return mean[d] end
  return v end

-- standardized copies of the free columns, for choosing whom to label
local sdv = {}
for d = 1, D do
  local v = 0
  for _, r in ipairs(pool) do v = v + (val(r, d) - mean[d])^2 end
  sdv[d] = math.sqrt(v / (#pool - 1)) + 1e-9 end
local Z = {}
for i, r in ipairs(pool) do
  local z = {}
  for d = 1, D do z[d] = (val(r, d) - mean[d]) / sdv[d] end
  Z[i] = z end
local function dist2(a, b)
  local s = 0
  for d = 1, D do s = s + (a[d] - b[d])^2 end
  return s end

print(("loaded %d players, %d free columns"):format(#pool, D))

-- 2. choose whom to label: k-means++ seeding -------------------------------
local chosen, isChosen, near = {}, {}, {}
local first = ezr.rand(#Z)
chosen[1], isChosen[first] = first, true
for i = 1, #Z do near[i] = dist2(Z[i], Z[first]) end
while #chosen < BUDGET and #chosen < #Z do
  local tot = 0
  for i = 1, #Z do if not isChosen[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, #Z do
    if not isChosen[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = #Z, 1, -1 do if not isChosen[i] then pick = i; break end end end
  chosen[#chosen+1], isChosen[pick] = pick, true
  for i = 1, #Z do
    local dd = dist2(Z[i], Z[pick])
    if dd < near[i] then near[i] = dd end end end

local L = {}        -- labelled: {i=, ovr=, age=}
for _, i in ipairs(chosen) do
  if oracle.spent() >= BUDGET then break end
  local g = oracle.label(i - 1)          -- oracle rows are 0-based
  if type(g["OVR+"]) == "number" then
    L[#L+1] = {i = i, ovr = g["OVR+"], age = g["Age-"]} end end
print(("labelled %d players (oracle spent %d / %d)"):format(
  #L, oracle.spent(), BUDGET))

-- 3. helpers ----------------------------------------------------------------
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

local function stats(t)
  local n, s = #t, 0
  for _, x in ipairs(t) do s = s + x end
  local m = n > 0 and s / n or 0
  local v = 0
  for _, x in ipairs(t) do v = v + (x - m)^2 end
  return m, n > 1 and v / (n - 1) or 0, n end

-- low-rated = bottom third of the labelled OVR+ values
local function lowCut(sample)
  local o = {}
  for _, p in ipairs(sample) do o[#o+1] = p.ovr end
  table.sort(o)
  return o[math.max(1, math.floor(#o / 3))] end

-- signed Cohen's d of every column: rest minus low
local function blames(sample)
  local cut = lowCut(sample)
  local out = {}
  for d = 1, D do
    local lo, hi = {}, {}
    for _, p in ipairs(sample) do
      local v = val(pool[p.i], d)
      if p.ovr <= cut then lo[#lo+1] = v else hi[#hi+1] = v end end
    local ml, vl, nl = stats(lo)
    local mh, vh, nh = stats(hi)
    local b = 0
    if nl > 0 and nh > 0 then
      local sp = math.sqrt(((nl-1)*vl + (nh-1)*vh) / math.max(1, nl+nh-2))
      b = (mh - ml) / (sp + 1e-9) end
    out[d] = {d = d, blame = b, ml = ml, mh = mh, lo = lo, hi = hi} end
  return out, cut end

local function top(bl, k)
  local s = ezr.sorted(bl, function(a, b)
    if a.blame == b.blame then return a.d < b.d end
    return a.blame > b.blame end)
  local t = {}
  for j = 1, math.min(k, #s) do t[j] = s[j] end
  return t, s end

-- 4. the main analysis --------------------------------------------------------
local bl, cut = blames(L)
local _, ranked = top(bl, D)
local ys = {}
for _, p in ipairs(L) do ys[#ys+1] = p.ovr end

local nLow = 0
for _, p in ipairs(L) do if p.ovr <= cut then nLow = nLow + 1 end end
local mAll = stats(ys)
print(("\nlow-rated = OVR+ <= %s  (%d of %d labelled; sample mean OVR+ %.1f)")
  :format(tostring(cut), nLow, #L, mAll))

print("\nstats where the low-rated players fall furthest short of the rest:")
print(("  %-20s %8s %8s %7s %7s %7s"):format(
  "column", "low avg", "rest avg", "blame", "rho", "cliffs"))
for j = 1, math.min(12, #ranked) do
  local b = ranked[j]
  local xs = {}
  for _, p in ipairs(L) do xs[#xs+1] = val(pool[p.i], b.d) end
  local rho = spearman(xs, ys)
  local cl = ezr.cliffs(ezr.sorted(b.lo), ezr.sorted(b.hi))
  print(("  %-20s %8.1f %8.1f %7.2f %7.2f %7.2f"):format(
    XN[b.d], b.ml, b.mh, b.blame, rho, cl)) end

-- 5. stability: bootstrap the top 3 -------------------------------------------
local hits = {}
for d = 1, D do hits[d] = 0 end
for _ = 1, BOOTS do
  local s = {}
  for _ = 1, #L do s[#s+1] = L[ezr.rand(#L)] end
  local t = top((blames(s)), 3)
  for _, b in ipairs(t) do hits[b.d] = hits[b.d] + 1 end end
print(("\nbootstrap (%d resamples): how often each stat lands in the top 3"):format(BOOTS))
local hs = {}
for d = 1, D do if hits[d] > 0 then hs[#hs+1] = d end end
hs = ezr.sorted(hs, function(a, b)
  if hits[a] == hits[b] then return a < b end
  return hits[a] > hits[b] end)
for j = 1, math.min(8, #hs) do
  print(("  %-20s %5.1f%%"):format(XN[hs[j]], 100 * hits[hs[j]] / BOOTS)) end

-- 6. a tree over the labelled players (leaf value = mean OVR+) ----------------
local ok, err = pcall(function()
  local tbl = ezr.Tbl{names}
  for _, p in ipairs(L) do
    local r = ezr.copy(pool[p.i])
    for d = 1, D do r[XJ[d]] = val(r, d) end
    r[OVR], r[AGE] = p.ovr, (type(p.age) == "number" and p.age or "?")
    tbl:add(r) end
  local tree = ezr.Tree(tbl, tbl.rows, function(r) return r[OVR] end)
  print("\nTree of OVR+ from free stats (d2h column here = mean OVR+;")
  print("lowest-OVR leaf is marked with the up arrow):")
  tree:show(tbl) end)
if not ok then print("\n(tree skipped: " .. tostring(err) .. ")") end

-- 7. answer -------------------------------------------------------------------
local t3 = top(bl, 3)
local said = {}
for j, b in ipairs(t3) do said[j] = XN[b.d] end
print(("\nAnswer: low-rated players are low-rated mainly because they lack %s, "
  .. "then %s, then %s."):format(said[1], said[2], said[3]))
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))
local q = {}
for j, s in ipairs(said) do q[j] = '"' .. s .. '"' end
print('{"stats": [' .. table.concat(q, ", ") .. ']}')
