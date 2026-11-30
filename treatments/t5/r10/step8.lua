-- step8.lua: "Which one stat should this youngster work on to raise
-- his rating the most?"
-- For each youngster (scout1000 rows 8, 263, 311, 398, 433, 443, 466,
-- 477, 501, 899), find the one trainable stat whose improvement
-- raises his predicted OVR the most.
-- 1. Spend the 50 labels in two parts:
--    a. buy the 10 youngsters, so we know their true current OVR;
--    b. spread the other 40 with k-means (k = 40) on the free
--       columns, buying the pool player nearest each centroid.
-- 2. Model OVR with ridge regression on the detail stats, plus a
--    goalkeeper flag and keeper x GK-stat terms. The six face stats
--    (PAC..PHY) are left out because they are summaries of the
--    detail stats, so "train Finishing" means one feature moves.
--    Lambda is picked by exact leave-one-out error.
-- 3. Make the advice personal. Refit the ridge for each youngster,
--    giving more weight to labelled players who resemble him (a
--    Gaussian kernel on free-column distance).
-- 4. Simulate training. Raise each candidate stat by up to 10 points
--    (never above 99), then predict the OVR gain. Keepers may only
--    train GK stats. Outfield players may only train outfield
--    detail stats. Advise the stat with the largest predicted gain.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local DELTA  = 10
local KIDS   = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------
local src    = ezr.csv(PATH)
local header = src()
local pool   = {}
for row in src do pool[#pool + 1] = row end
print(("pool: %d players; youngsters to advise: %d"):format(#pool, #KIDS))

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

local function zv(j, v)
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

local FACE = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1}
local GKN  = {"GK Diving", "GK Handling", "GK Kicking",
              "GK Positioning", "GK Reflexes"}
local GKSET = {}
for _, nm in ipairs(GKN) do GKSET[nm] = true end
local NOTRAIN = {["Weak foot"]=1, ["Skill moves"]=1}

local fx = {}                       -- detail columns used as features
for _, j in ipairs(xs) do
  if not FACE[header[j]] then fx[#fx + 1] = j end
end

-- features; (oj, ov) optionally overrides one raw cell
local function features(r, oj, ov)
  local function raw(j) if j == oj then return ov end; return r[j] end
  local f = {1}
  for _, j in ipairs(fx) do f[#f + 1] = zv(j, raw(j)) end
  local g = isGK(r) and 1 or 0
  f[#f + 1] = g
  for _, nm in ipairs(GKN) do
    local j = colAt[nm]
    f[#f + 1] = g * zv(j, raw(j))
  end
  return f
end

-- labelling ---------------------------------------------------------
local labelled, known = {}, {}
local function buy(i)
  if known[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)
  local l = {i = i, row = pool[i], ovr = g["OVR+"], age = g["Age-"]}
  labelled[#labelled + 1] = l
  known[i] = l
end
for _, k in ipairs(KIDS) do buy(k + 1) end
print(("bought the %d youngsters (spent %d of %d)"):format(
  #KIDS, oracle.spent(), BUDGET))

-- k-means over the pool (free columns) -----------------------------
local Z, D = {}, #xs
for i, r in ipairs(pool) do
  local v = {}
  for k, j in ipairs(xs) do v[k] = zv(j, r[j]) end
  Z[i] = v
end

local function d2(a, b)
  local s = 0
  for k = 1, D do local e = a[k] - b[k]; s = s + e * e end
  return s
end

local K = BUDGET - oracle.spent()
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

for c = 1, K do
  local bi, bd = nil, math.huge
  for i = 1, #pool do
    if not known[i] then
      local d = d2(Z[i], cents[c])
      if d < bd then bd, bi = d, i end
    end
  end
  if bi then buy(bi) end
end
local ngk = 0
for _, l in ipairs(labelled) do if isGK(l.row) then ngk = ngk + 1 end end
print(("labelled %d players in all (%d keepers), spent %d of %d"):format(
  #labelled, ngk, oracle.spent(), BUDGET))

-- ridge regression ----------------------------------------------------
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

local X, Y = {}, {}
for i, l in ipairs(labelled) do X[i] = features(l.row); Y[i] = l.ovr end
local n, p = #X, #X[1]

-- weighted ridge: returns weights and the inverse used
local function fitW(W, lambda)
  local A, b = {}, {}
  for a = 1, p do
    A[a], b[a] = {}, 0
    for c = 1, p do A[a][c] = 0 end
  end
  for i = 1, n do
    local f, w = X[i], W[i]
    for a = 1, p do
      local fa = f[a] * w
      if fa ~= 0 then
        b[a] = b[a] + fa * Y[i]
        local row = A[a]
        for c = 1, p do row[c] = row[c] + fa * f[c] end
      end
    end
  end
  for a = 1, p do A[a][a] = A[a][a] + (a == 1 and 1e-8 or lambda) end
  local inv = invert(A, p)
  local coef = {}
  for a = 1, p do
    local s = 0
    for c = 1, p do s = s + inv[a][c] * b[c] end
    coef[a] = s
  end
  return coef, inv
end

local function dot(w, f)
  local s = 0
  for a = 1, p do s = s + w[a] * f[a] end
  return s
end

-- pick lambda by exact leave-one-out (unweighted)
local ones = {}
for i = 1, n do ones[i] = 1 end
local bestL, bestE = nil, math.huge
print("\nridge lambda -> leave-one-out MAE (OVR)")
for _, lam in ipairs({0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300}) do
  local w, inv = fitW(ones, lam)
  local err = 0
  for i = 1, n do
    local f, h = X[i], 0
    for a = 1, p do
      local s = 0
      for c = 1, p do s = s + inv[a][c] * f[c] end
      h = h + f[a] * s
    end
    err = err + math.abs((Y[i] - dot(w, f)) / math.max(1 - h, 1e-3))
  end
  err = err / n
  print(("  %7.2f  %6.3f"):format(lam, err))
  if err < bestE then bestL, bestE = lam, err end
end
print(("chosen lambda %.2f (LOO MAE %.2f OVR points)"):format(bestL, bestE))

-- advice per youngster -------------------------------------------------
local advice, order = {}, {}
print(("\nadvice: raise each stat by up to %d points, predict the OVR gain"):format(DELTA))
for _, k in ipairs(KIDS) do
  local i   = k + 1
  local r   = pool[i]
  local gk  = isGK(r)

  -- kernel weights: labelled players like him count more
  local ds = {}
  for t, l in ipairs(labelled) do ds[t] = math.sqrt(d2(Z[i], Z[l.i])) end
  local sd2 = ezr.sorted(ds)
  local h = sd2[math.floor(#sd2 / 2) + 1] + 1e-9
  local W = {}
  for t = 1, n do W[t] = 1 + 4 * math.exp(-(ds[t] / h) ^ 2 / 2) end
  local w = fitW(W, bestL)

  local base = dot(w, features(r))
  local gains = {}
  for _, j in ipairs(fx) do
    local nm = header[j]
    local ok = not NOTRAIN[nm] and
               ((gk and GKSET[nm]) or (not gk and not GKSET[nm]))
    local x = r[j]
    if ok and num(x) then
      local nv = math.min(99, x + DELTA)
      if nv > x then
        gains[#gains + 1] = {name = nm, x = x, nv = nv,
                             gain = dot(w, features(r, j, nv)) - base}
      end
    end
  end
  table.sort(gains, function(a, b)
    if a.gain ~= b.gain then return a.gain > b.gain end
    return a.name < b.name end)

  local l = known[i]
  print(("\nrow %d (%s, age %s, true OVR %s, model OVR %.1f):"):format(
    k, gk and "GK" or "outfield", tostring(l.age), tostring(l.ovr), base))
  for t = 1, math.min(3, #gains) do
    local g = gains[t]
    print(("  %d. %-18s %3d -> %3d   predicted OVR %+.2f"):format(
      t, g.name, g.x, g.nv, g.gain))
  end
  local pick = gains[1] and gains[1].name or "Reactions"
  advice[k] = pick
  order[#order + 1] = k
end

print("\nanswer: the one stat each youngster should work on:")
for _, k in ipairs(order) do
  print(("  row %4d -> %s"):format(k, advice[k]))
end
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for _, k in ipairs(order) do
  parts[#parts + 1] = ('"%d": "%s"'):format(k, advice[k])
end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
