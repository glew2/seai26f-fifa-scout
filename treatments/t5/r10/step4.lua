-- step4.lua: "As new scouting reports come in one at a time, tell me
-- right away if each player is worth a closer look"
-- "Worth a closer look" = an unusually good young player: high OVR+
-- and low Age-, the same two goals as step 1.
-- 1. Before the stream starts, spend the 50 labels on the pool. Use
--    k-means (k = 50) on the free columns, then buy the pool player
--    nearest each centroid. This covers every kind of player.
-- 2. Fit two ridge regressions on the free stats: one for OVR, one
--    for Age. Features are the stats, a goalkeeper flag, and keeper
--    x face-stat terms. Pick each lambda by exact leave-one-out error.
-- 3. Score each player by distance to heaven (d2h) over the two
--    predicted goals, normalized as ezr does (0 = best).
-- 4. Stream the reports in file order. For each report, predict its
--    score and add it to the running list of scores (the pool plus
--    the reports seen so far). Flag the report if it sits in the best
--    10% of that list. Each decision uses only the pool, the labels,
--    and the reports already seen.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local SPATH  = "../../../data/stream_reports.csv"
local BUDGET = 50
local TOP    = 0.10   -- flag the best 10% seen so far

ezr.srand(ezr.the.seed)

-- load pool -------------------------------------------------------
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

-- column stats from the pool only (free columns) -------------------
local mu, sd = {}, {}
for _, j in ipairs(xs) do
  local n, s, s2 = 0, 0, 0
  for _, r in ipairs(pool) do
    local v = r[j]
    if type(v) == "number" then n = n + 1; s = s + v; s2 = s2 + v * v end
  end
  mu[j] = n > 0 and s / n or 0
  local var = n > 1 and (s2 - s * s / n) / (n - 1) or 1
  sd[j] = math.sqrt(math.max(var, 1e-12))
end

local function z(r, j)
  local v = r[j]
  if type(v) ~= "number" then v = mu[j] end
  return (v - mu[j]) / sd[j]
end

-- a keeper's face stats mirror his GK stats
local function isGK(r)
  local function eq(a, b)
    return type(r[a]) == "number" and type(r[b]) == "number"
           and math.abs(r[a] - r[b]) < 1e-9
  end
  return eq(colAt["GK Diving"], colAt["PAC"]) and
         eq(colAt["GK Handling"], colAt["SHO"])
end

local FACE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}

local function features(r)
  local f = {1}
  for _, j in ipairs(xs) do f[#f + 1] = z(r, j) end
  local g = isGK(r) and 1 or 0
  f[#f + 1] = g
  for _, name in ipairs(FACE) do f[#f + 1] = g * z(r, colAt[name]) end
  return f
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
  local c0 = {}
  local first = Z[ezr.rand(#Z)]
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
    labelled[#labelled + 1] = {i = bi, row = pool[bi],
                               ovr = g["OVR+"], age = g["Age-"]}
  end
end
local ngk = 0
for _, l in ipairs(labelled) do if isGK(l.row) then ngk = ngk + 1 end end
print(("labelled %d pool players (%d keepers), spent %d of %d"):format(
  #labelled, ngk, oracle.spent(), BUDGET))

-- ridge regression with exact leave-one-out --------------------------
local function invert(A, p)
  local M = {}
  for i = 1, p do
    M[i] = {}
    for j = 1, p do M[i][j] = A[i][j] end
    for j = 1, p do M[i][p + j] = (i == j) and 1 or 0 end
  end
  for col = 1, p do
    local piv, best = col, math.abs(M[col][col])
    for r = col + 1, p do
      if math.abs(M[r][col]) > best then piv, best = r, math.abs(M[r][col]) end
    end
    M[col], M[piv] = M[piv], M[col]
    local pv = M[col][col]
    if math.abs(pv) < 1e-12 then pv = 1e-12 end
    for j = 1, 2 * p do M[col][j] = M[col][j] / pv end
    for r = 1, p do
      if r ~= col then
        local f = M[r][col]
        if f ~= 0 then
          for j = 1, 2 * p do M[r][j] = M[r][j] - f * M[col][j] end
        end
      end
    end
  end
  local inv = {}
  for i = 1, p do
    inv[i] = {}
    for j = 1, p do inv[i][j] = M[i][p + j] end
  end
  return inv
end

local X = {}
for i, l in ipairs(labelled) do X[i] = features(l.row) end
local n, p = #X, #X[1]

local XtX = {}
for a = 1, p do
  XtX[a] = {}
  for b = 1, p do XtX[a][b] = 0 end
end
for i = 1, n do
  local f = X[i]
  for a = 1, p do
    for b = 1, p do XtX[a][b] = XtX[a][b] + f[a] * f[b] end
  end
end

local LAMBDAS = {0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300}
local invs = {}
for k, lam in ipairs(LAMBDAS) do
  local A = {}
  for a = 1, p do
    A[a] = {}
    for b = 1, p do A[a][b] = XtX[a][b] end
    A[a][a] = A[a][a] + (a == 1 and 1e-8 or lam)
  end
  local inv = invert(A, p)
  local h = {}
  for i = 1, n do
    local f, s = X[i], 0
    for a = 1, p do
      local t = 0
      for b = 1, p do t = t + inv[a][b] * f[b] end
      s = s + f[a] * t
    end
    h[i] = s
  end
  invs[k] = {inv = inv, h = h}
end

local function fitFor(Y, name)
  local XtY = {}
  for a = 1, p do
    local s = 0
    for i = 1, n do s = s + X[i][a] * Y[i] end
    XtY[a] = s
  end
  local bestW, bestL, bestE = nil, nil, math.huge
  for k, lam in ipairs(LAMBDAS) do
    local inv, h = invs[k].inv, invs[k].h
    local w = {}
    for a = 1, p do
      local s = 0
      for b = 1, p do s = s + inv[a][b] * XtY[b] end
      w[a] = s
    end
    local err = 0
    for i = 1, n do
      local pred = 0
      for a = 1, p do pred = pred + w[a] * X[i][a] end
      err = err + math.abs((Y[i] - pred) / math.max(1 - h[i], 1e-3))
    end
    err = err / n
    if err < bestE then bestW, bestL, bestE = w, lam, err end
  end
  print(("  %-4s ridge: lambda %.2f, leave-one-out MAE %.2f"):format(
    name, bestL, bestE))
  local lo, hi = math.huge, -math.huge
  for _, y in ipairs(Y) do lo = math.min(lo, y); hi = math.max(hi, y) end
  return function(f)
    local s = 0
    for a = 1, p do s = s + bestW[a] * f[a] end
    return math.max(lo - 5, math.min(hi + 5, s))
  end
end

local Yovr, Yage = {}, {}
for i, l in ipairs(labelled) do Yovr[i], Yage[i] = l.ovr, l.age end
print("\nmodels learned from the labels:")
local predOvr = fitFor(Yovr, "OVR")
local predAge = fitFor(Yage, "Age")

-- d2h over the two goals, normalized like ezr -----------------------
local ovrNum, ageNum = ezr.adds(Yovr), ezr.adds(Yage)
local function d2h(ovr, age)
  local a = 1 - ovrNum:norm(ovr)   -- heaven for OVR+ is 1
  local b = ageNum:norm(age)       -- heaven for Age- is 0
  return math.sqrt((a * a + b * b) / 2)
end

local function guess(r)
  local f = features(r)
  local o, a = predOvr(f), predAge(f)
  return o, a, d2h(o, a)
end

-- reference scores: the pool (true goals where we bought them) ------
local known = {}
for _, l in ipairs(labelled) do known[l.i] = l end
local scores = {}
for i, r in ipairs(pool) do
  local l = known[i]
  if l then scores[#scores + 1] = d2h(l.ovr, l.age)
  else
    local _, _, s = guess(r)
    scores[#scores + 1] = s
  end
end
table.sort(scores)

local function insert(t, v)        -- keep t sorted
  local lo, hi = 1, #t + 1
  while lo < hi do
    local mid = math.floor((lo + hi) / 2)
    if t[mid] < v then lo = mid + 1 else hi = mid end
  end
  table.insert(t, lo, v)
end

local function cutoff(t)
  return t[math.max(1, math.floor(TOP * #t))]
end
print(("\nstarting cutoff (best %d%% of pool): d2h <= %.3f"):format(
  TOP * 100, cutoff(scores)))

-- the stream: one report at a time, decided on arrival --------------
local stream = ezr.csv(SPATH)
stream()                                  -- skip header
local flagged, seen = {}, 0
print("\nreports flagged as they arrive:")
print(("  %5s %7s %7s %6s %7s"):format("row", "predOVR", "predAge", "d2h", "cutoff"))
for r in stream do
  local id = seen
  seen = seen + 1
  local o, a, s = guess(r)
  insert(scores, s)
  local cut = cutoff(scores)
  if s <= cut then
    flagged[#flagged + 1] = id
    print(("  %5d %7.1f %7.1f %6.3f %7.3f%s"):format(
      id, o, a, s, cut, isGK(r) and "  (GK)" or ""))
  end
end
print(("\nread %d reports, flagged %d for a closer look"):format(
  seen, #flagged))
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for i, v in ipairs(flagged) do parts[i] = tostring(v) end
print('{"flagged": [' .. table.concat(parts, ", ") .. ']}')
