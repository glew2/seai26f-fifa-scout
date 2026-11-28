-- step5.lua: "Why are the low-rated players low-rated?"
-- Plan (budget: at most 50 labels):
--   1. Pick 50 players by COVERAGE. Greedy farthest-point (k-center) in
--      ezr's x-space gives a spread of weak, average and strong players.
--   2. Buy their OVR+ (and Age-) labels.
--   3. Call the bottom third of the labelled OVR+ values "low-rated" and
--      compare that group against the rest on every free stat:
--        a. Cliff's delta: how often a "rest" player beats a "low" player
--           on that stat;
--        b. Spearman rho between the stat and OVR+ over all labels;
--        c. ezr's cohen/cliffs/ks `same` test, as a significance check.
--      Blame = mean of (a) and (b). The stats with the biggest positive
--      blame are the ones on which low-rated players fall furthest behind.
--   4. Confirm with ezr's discretizer: the best single cut (and the next
--      cut on the weak side) that separates low from high OVR+.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(PATH))
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local ovrAt, ageAt = at["OVR+"], at["Age-"]

local function clean(r)
  for _, c in ipairs(tbl.cols.x) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end
for _, r in ipairs(tbl.rows) do clean(r) end

--------------------------------------------------------------------------
-- 1. greedy farthest-point selection
--------------------------------------------------------------------------
local P = #tbl.rows
local near, chosen = {}, {}
for k = 1, P do near[k] = math.huge end
local cent = {}
for _, c in ipairs(tbl.cols.x) do cent[c.at] = c:mid() end
for _, y in ipairs(tbl.cols.y) do cent[y.at] = "?" end

local function choose(k)
  local r = tbl.rows[k]
  chosen[#chosen+1] = r
  for j = 1, P do
    local d = tbl:distx(tbl.rows[j], r)
    if d < near[j] then near[j] = d end
  end
end
local seed, sd = 1, math.huge
for k, r in ipairs(tbl.rows) do
  local d = tbl:distx(cent, r)
  if d < sd then seed, sd = k, d end
end
choose(seed)
while #chosen < BUDGET do
  local far, fd = nil, -1
  for k = 1, P do if near[k] > fd then far, fd = k, near[k] end end
  if fd <= 0 then break end
  choose(far)
end

--------------------------------------------------------------------------
-- 2. buy labels
--------------------------------------------------------------------------
local ys = {}
for k, r in ipairs(chosen) do
  local l = oracle.label(idx[r])
  r[ovrAt], r[ageAt] = l["OVR+"], l["Age-"]
  ys[k] = l["OVR+"]
end
local n = #chosen
print(("labelled %d players (spent %d of %d)"):format(n, oracle.spent(), BUDGET))

local sy = ezr.sorted(ys)
local thr = sy[math.max(1, math.floor(n / 3))]
local isLow, nLow = {}, 0
for k = 1, n do
  isLow[k] = ys[k] <= thr
  if isLow[k] then nLow = nLow + 1 end
end
if nLow == n then          -- guard against ties swallowing everyone
  thr = sy[1]
  nLow = 0
  for k = 1, n do isLow[k] = ys[k] <= thr; if isLow[k] then nLow = nLow + 1 end end
end
print(("OVR+ range %s..%s; 'low-rated' = OVR+ <= %s (%d low, %d rest)")
      :format(ezr.show(sy[1]), ezr.show(sy[n]), ezr.show(thr), nLow, n - nLow))

--------------------------------------------------------------------------
-- 3. per-stat blame
--------------------------------------------------------------------------
local function rankify(t)
  local ix = {}
  for k = 1, #t do ix[k] = k end
  table.sort(ix, function(a, b) return t[a] < t[b] end)
  local r, k = {}, 1
  while k <= #ix do
    local j = k
    while j < #ix and t[ix[j+1]] == t[ix[k]] do j = j + 1 end
    for m = k, j do r[ix[m]] = (k + j) / 2 end
    k = j + 1
  end
  return r
end

local function pearson(a, b)
  local m = #a
  local ma, mb = 0, 0
  for k = 1, m do ma, mb = ma + a[k], mb + b[k] end
  ma, mb = ma / m, mb / m
  local sab, saa, sbb = 0, 0, 0
  for k = 1, m do
    local da, db = a[k] - ma, b[k] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db
  end
  return sab / math.sqrt(saa * sbb + 1e-32)
end

local ry = rankify(ys)
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local v, lo, rest = {}, {}, {}
  for k, r in ipairs(chosen) do
    v[k] = r[c.at]
    if isLow[k] then lo[#lo+1] = v[k] else rest[#rest+1] = v[k] end
  end
  local gt, lt = 0, 0
  for _, a in ipairs(lo) do
    for _, b in ipairs(rest) do
      if b > a then gt = gt + 1 elseif b < a then lt = lt + 1 end
    end
  end
  local delta = (gt - lt) / math.max(1, #lo * #rest)
  local rho = pearson(rankify(v), ry)
  local sl, sr = ezr.sorted(lo), ezr.sorted(rest)
  blame[#blame+1] = {
    name = c.name, delta = delta, rho = rho,
    score = (delta + rho) / 2,
    muLow = ezr.adds(lo).mu, muRest = ezr.adds(rest).mu,
    real = #lo > 1 and #rest > 1 and not ezr.same(sl, sr) }
end
table.sort(blame, function(a, b) return a.score > b.score end)

print("\nstats where low-rated players fall furthest behind (blame = mean of delta, rho):")
print(("  %-20s %7s %7s %7s %8s %8s  %s")
      :format("stat", "blame", "delta", "rho", "meanLow", "meanRest", "differ?"))
for k = 1, math.min(12, #blame) do
  local b = blame[k]
  print(("  %-20s %7.2f %7.2f %7.2f %8.1f %8.1f  %s"):format(
    b.name, b.score, b.delta, b.rho, b.muLow, b.muRest, b.real and "yes" or "no"))
end
print("\nleast to blame (low-rated players are not behind here):")
for k = math.max(1, #blame - 3), #blame do
  local b = blame[k]
  print(("  %-20s %7.2f %7.2f %7.2f %8.1f %8.1f"):format(
    b.name, b.score, b.delta, b.rho, b.muLow, b.muRest))
end

--------------------------------------------------------------------------
-- 4. confirm with ezr's discretizer: best cuts on OVR+
--------------------------------------------------------------------------
local Y = function(r) return r[ovrAt] end
local function describe(rows, label)
  local b = tbl:bestcut(rows, Y, ezr.Num, ezr.least())
  if not b then print(("  %s: no useful cut"):format(label)); return nil end
  local c = tbl.cols.all[b[2]]
  local yes, no = tbl:divide(rows, c, b[3])
  local my, mn = ezr.adds(ezr.map(yes, Y)).mu, ezr.adds(ezr.map(no, Y)).mu
  print(("  %s: %s <= %s -> mean OVR %.1f (n=%d) | > %s -> mean OVR %.1f (n=%d)")
        :format(label, c.name, ezr.show(b[3]), my, #yes,
                ezr.show(b[3]), mn, #no))
  return (my <= mn) and yes or no
end
print("\nezr best cuts on the labelled players (target OVR+):")
local weak = describe(chosen, "split 1")
if weak and #weak >= 2 * ezr.the.leaf then describe(weak, "split 2 (weak side)") end

--------------------------------------------------------------------------
-- answer
--------------------------------------------------------------------------
local top = {}
for k = 1, #blame do
  if #top >= 3 then break end
  top[#top+1] = blame[k].name
end
print(("\nAnswer: low-rated players are low-rated mostly because of weak %s, %s and %s.")
      :format(top[1], top[2], top[3]))
print(("labels spent %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for _, s in ipairs(top) do out[#out+1] = '"' .. s .. '"' end
print('{"stats": [' .. table.concat(out, ", ") .. ']}')
