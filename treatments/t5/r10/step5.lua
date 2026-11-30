-- step5.lua: "Why are the low-rated players low-rated?"
-- 1. Spend the 50 labels on a spread of players: k-means (k = 50)
--    on the free columns, then buy the pool player nearest each
--    centroid, so every kind of player gets labelled.
-- 2. Split the labelled outfield players into "low" (bottom third
--    by OVR) and "the rest". Keepers are left out of the blame:
--    their outfield stats are low by design, not why they rate low.
-- 3. For every free stat, measure how far the low group falls below
--    the rest. The blame score is the signed Cohen's d (rest minus
--    low, in pooled-sd units). We confirm it with a Spearman rank
--    correlation against OVR and with ezr's `same` test.
-- 4. Report the stats with the biggest shortfall, worst first.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local LOWF   = 1/3

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------
local src    = ezr.csv(PATH)
local header = src()
local pool   = {}
for row in src do pool[#pool + 1] = row end
print(("pool: %d players"):format(#pool))

local colAt, xs = {}, {}
for j, name in ipairs(header) do
  colAt[name] = j
  if not name:find"[+-]$" then xs[#xs + 1] = j end
end

local function num(v) return type(v) == "number" end

local mu, sd = {}, {}
for _, j in ipairs(xs) do
  local n, s, s2 = 0, 0, 0
  for _, r in ipairs(pool) do
    local v = r[j]
    if num(v) then n = n + 1; s = s + v; s2 = s2 + v * v end
  end
  mu[j] = n > 0 and s / n or 0
  local var = n > 1 and (s2 - s * s / n) / (n - 1) or 1
  sd[j] = math.sqrt(math.max(var, 1e-12))
end

local function z(r, j)
  local v = r[j]
  if not num(v) then v = mu[j] end
  return (v - mu[j]) / sd[j]
end

-- a keeper's face stats mirror his GK stats
local function isGK(r)
  local function eq(a, b)
    return num(r[a]) and num(r[b]) and math.abs(r[a] - r[b]) < 1e-9
  end
  return eq(colAt["GK Diving"], colAt["PAC"]) and
         eq(colAt["GK Handling"], colAt["SHO"])
end

-- k-means over the pool (free columns) -----------------------------
local Z, D = {}, #xs
for i, r in ipairs(pool) do
  local v = {}
  for k, j in ipairs(xs) do v[k] = z(r, j) end
  Z[i] = v
end

local function d2(a, b)
  local s = 0
  for k = 1, D do local e = a[k] - b[k]; s = s + e * e end
  return s
end

local K = BUDGET
local cents = {}
do
  local c0, first = {}, Z[ezr.rand(#Z)]
  for k = 1, D do c0[k] = first[k] end
  cents[1] = c0
end
local near = {}
for i = 1, #Z do near[i] = d2(Z[i], cents[1]) end
while #cents < K do                    -- k-means++ seeding
  local tot = 0
  for i = 1, #Z do tot = tot + near[i] end
  local t, pick = ezr.rand() * tot, #Z
  for i = 1, #Z do
    t = t - near[i]
    if t <= 0 then pick = i; break end
  end
  local c = {}
  for k = 1, D do c[k] = Z[pick][k] end
  cents[#cents + 1] = c
  for i = 1, #Z do near[i] = math.min(near[i], d2(Z[i], c)) end
end

for _ = 1, 12 do
  local sums, ns = {}, {}
  for c = 1, K do
    sums[c], ns[c] = {}, 0
    for k = 1, D do sums[c][k] = 0 end
  end
  for i = 1, #Z do
    local bi, bd = 1, math.huge
    for c = 1, K do
      local d = d2(Z[i], cents[c])
      if d < bd then bd, bi = d, c end
    end
    ns[bi] = ns[bi] + 1
    for k = 1, D do sums[bi][k] = sums[bi][k] + Z[i][k] end
  end
  for c = 1, K do
    if ns[c] > 0 then
      for k = 1, D do cents[c][k] = sums[c][k] / ns[c] end
    end
  end
end

-- buy the pool player nearest each centroid -------------------------
local picked, labelled = {}, {}
for c = 1, K do
  local bi, bd = nil, math.huge
  for i = 1, #pool do
    if not picked[i] then
      local d = d2(Z[i], cents[c])
      if d < bd then bd, bi = d, i end
    end
  end
  if bi and oracle.spent() < BUDGET then
    picked[bi] = true
    local g = oracle.label(bi - 1)
    labelled[#labelled + 1] = {row = pool[bi], ovr = g["OVR+"],
                               gk = isGK(pool[bi])}
  end
end

local study = {}
for _, l in ipairs(labelled) do
  if not l.gk then study[#study + 1] = l end
end
if #study < 15 then study = labelled end   -- too few outfielders
print(("labelled %d players, studying %d outfield players, spent %d of %d"):format(
  #labelled, #study, oracle.spent(), BUDGET))

-- low vs rest ---------------------------------------------------------
local ovrs = {}
for i, l in ipairs(study) do ovrs[i] = l.ovr end
local so = ezr.sorted(ovrs)
local cut = so[math.max(1, math.floor(LOWF * #so))]
local low, rest = {}, {}
for _, l in ipairs(study) do
  if l.ovr <= cut then low[#low + 1] = l else rest[#rest + 1] = l end
end
print(("low-rated: OVR <= %s (%d players); rest: %d players"):format(
  tostring(cut), #low, #rest))

-- spearman ------------------------------------------------------------
local function rankOf(v)
  local idx = {}
  for i = 1, #v do idx[i] = i end
  table.sort(idx, function(a, b) return v[a] < v[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and v[idx[j + 1]] == v[idx[i]] do j = j + 1 end
    for k = i, j do r[idx[k]] = (i + j) / 2 end
    i = j + 1
  end
  return r
end

local function pearson(a, b)
  local n, ma, mb = #a, 0, 0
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

local rOvr = rankOf(ovrs)

-- blame each free stat ------------------------------------------------
local GKCOL = {["GK Diving"]=1, ["GK Handling"]=1, ["GK Kicking"]=1,
               ["GK Positioning"]=1, ["GK Reflexes"]=1}
local blame = {}
for _, j in ipairs(xs) do
  local name = header[j]
  if not GKCOL[name] then
    local lv, rv, all = {}, {}, {}
    for _, l in ipairs(low)  do if num(l.row[j]) then lv[#lv+1] = l.row[j] end end
    for _, l in ipairs(rest) do if num(l.row[j]) then rv[#rv+1] = l.row[j] end end
    for i, l in ipairs(study) do all[i] = num(l.row[j]) and l.row[j] or mu[j] end
    if #lv > 1 and #rv > 1 then
      local a, b = ezr.adds(lv), ezr.adds(rv)
      local n, m = a.n, b.n
      local psd = math.sqrt(((n-1)*a:div()^2 + (m-1)*b:div()^2)/(n+m-2))
      local d = (b.mu - a.mu) / (psd + 1e-32)
      local ls, rs = ezr.sorted(lv), ezr.sorted(rv)
      blame[#blame + 1] = {name = name, d = d, lowMu = a.mu, restMu = b.mu,
                           rho = pearson(rankOf(all), rOvr),
                           differ = not ezr.same(ls, rs)}
    end
  end
end
-- biggest shortfall first; ties broken by correlation
table.sort(blame, function(p, q)
  if p.d ~= q.d then return p.d > q.d end
  return p.rho > q.rho end)

print("\nstats where low-rated players fall furthest behind:")
print(("  %-20s %7s %7s %7s %6s  %s"):format(
  "stat", "lowMean", "restMu", "cohenD", "rho", "test"))
for k = 1, math.min(12, #blame) do
  local b = blame[k]
  print(("  %-20s %7.1f %7.1f %7.2f %6.2f  %s"):format(
    b.name, b.lowMu, b.restMu, b.d, b.rho,
    b.differ and "different" or "same"))
end

-- prefer stats that also pass the significance test and correlate
local top = {}
for _, b in ipairs(blame) do
  if #top < 3 and b.differ and b.rho > 0 then top[#top + 1] = b.name end
end
for _, b in ipairs(blame) do
  if #top >= 3 then break end
  local have = false
  for _, t in ipairs(top) do if t == b.name then have = true end end
  if not have then top[#top + 1] = b.name end
end

print("\nanswer: low-rated players are low-rated mostly because of weak:")
for k, nme in ipairs(top) do print(("  %d. %s"):format(k, nme)) end
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for i, nme in ipairs(top) do parts[i] = '"' .. nme .. '"' end
print('{"stats": [' .. table.concat(parts, ", ") .. ']}')
