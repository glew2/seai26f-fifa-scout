-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- The answer is a Pareto front over the two goals: OVR+ (higher is
-- better) and Age- (lower is better). A player is on the front if no
-- other labelled player is at least as good on both goals and strictly
-- better on one.
-- 1. Spread the first 30 labels: run k-means (k = 30) on the free
--    columns, then buy the pool player nearest each centroid.
-- 2. Fit two ridge regressions on the free stats, one for OVR and one
--    for Age. Each lambda is picked by exact leave-one-out error.
-- 3. Spend the other 20 labels in rounds of 5. Each round:
--    a. predict both goals for every unlabelled player;
--    b. count how many players dominate each one, using true goals
--       for bought players and predicted goals for the rest;
--    c. buy the unlabelled players with the fewest dominators, so
--       the labels go to likely front members;
--    d. refit the models.
-- 4. Report the Pareto front of the 50 labelled players, using their
--    true goals, from best rated to youngest.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local SPREAD = 30
local BATCH  = 5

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

local FACE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}

local function features(r)
  local f = {1}
  for _, j in ipairs(xs) do f[#f + 1] = z(r, j) end
  local g = isGK(r) and 1 or 0
  f[#f + 1] = g
  for _, name in ipairs(FACE) do f[#f + 1] = g * z(r, colAt[name]) end
  return f
end

local F = {}
for i, r in ipairs(pool) do F[i] = features(r) end

-- labelling ---------------------------------------------------------
local labelled, known = {}, {}
local function buy(i)
  if known[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)
  local l = {i = i, row = pool[i], ovr = g["OVR+"], age = g["Age-"]}
  labelled[#labelled + 1] = l
  known[i] = l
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

local K = SPREAD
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
print(("phase 1: labelled %d players spread by k-means (spent %d of %d)"):format(
  #labelled, oracle.spent(), BUDGET))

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

local LAMBDAS = {0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300}

local function fitModels(verbose)
  local X = {}
  for i, l in ipairs(labelled) do X[i] = F[l.i] end
  local n, p = #X, #X[1]
  local XtX = {}
  for a = 1, p do
    XtX[a] = {}
    for b = 1, p do XtX[a][b] = 0 end
  end
  for i = 1, n do
    local f = X[i]
    for a = 1, p do
      local fa, row = f[a], XtX[a]
      if fa ~= 0 then
        for b = 1, p do row[b] = row[b] + fa * f[b] end
      end
    end
  end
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
    if verbose then
      print(("  %-4s ridge (n=%d): lambda %.2f, leave-one-out MAE %.2f"):format(
        name, n, bestL, bestE))
    end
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
  return fitFor(Yovr, "OVR"), fitFor(Yage, "Age"),
         ezr.adds(Yovr), ezr.adds(Yage)
end

-- dominance ---------------------------------------------------------
-- a dominates b: OVR at least as high, Age at least as low, one strict
local function dominates(oa, aa, ob, ab)
  return oa >= ob and aa <= ab and (oa > ob or aa < ab)
end

-- phase 2: buy likely front members ----------------------------------
print("\nphase 2: buy players the models place near the front")
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local predOvr, predAge, ovrNum, ageNum = fitModels(true)
  local O, A = {}, {}
  for i = 1, #pool do
    local l = known[i]
    if l then O[i], A[i] = l.ovr, l.age
    else O[i], A[i] = predOvr(F[i]), predAge(F[i]) end
  end
  local cand = {}
  for i = 1, #pool do
    if not known[i] then
      local dom = 0
      for j = 1, #pool do
        if j ~= i and dominates(O[j], A[j], O[i], A[i]) then dom = dom + 1 end
      end
      local a = 1 - ovrNum:norm(O[i])
      local b = ageNum:norm(A[i])
      cand[#cand + 1] = {i = i, dom = dom, d2h = math.sqrt((a*a + b*b) / 2),
                         o = O[i], a = A[i]}
    end
  end
  table.sort(cand, function(p, q)
    if p.dom ~= q.dom then return p.dom < q.dom end
    if p.d2h ~= q.d2h then return p.d2h < q.d2h end
    return p.i < q.i end)
  local want = math.min(BATCH, BUDGET - oracle.spent(), #cand)
  if want <= 0 then break end
  for k = 1, want do
    local c = cand[k]
    buy(c.i)
    local l = known[c.i]
    print(("    round %d: row %4d predicted OVR %5.1f Age %4.1f (%d dominators) -> true OVR %s Age %s"):format(
      round, c.i - 1, c.o, c.a, c.dom, tostring(l.ovr), tostring(l.age)))
  end
end
print(("labelled %d players in all (spent %d of %d)"):format(
  #labelled, oracle.spent(), BUDGET))

-- the front from true goals ------------------------------------------
local front = {}
for _, l in ipairs(labelled) do
  local beaten = false
  for _, m in ipairs(labelled) do
    if m ~= l and dominates(m.ovr, m.age, l.ovr, l.age) then
      beaten = true; break end
  end
  if not beaten then front[#front + 1] = l end
end
table.sort(front, function(p, q)
  if p.ovr ~= q.ovr then return p.ovr > q.ovr end
  if p.age ~= q.age then return p.age < q.age end
  return p.i < q.i end)

print("\nbest trade-offs between rating and youth (Pareto front, true goals):")
print(("  %4s %6s %5s %5s  %s"):format("#", "row", "OVR", "Age", "note"))
for k, l in ipairs(front) do
  local note = ""
  if k == 1 then note = "highest rated" end
  if k == #front then note = (note ~= "" and note .. ", " or "") .. "youngest" end
  if isGK(l.row) then note = (note ~= "" and note .. ", " or "") .. "GK" end
  print(("  %4d %6d %5s %5s  %s"):format(
    k, l.i - 1, tostring(l.ovr), tostring(l.age), note))
end
print(("\n%d of %d labelled players are on the front: going down the list,"):format(
  #front, #labelled))
print("each step trades some rating for a younger player; no one else")
print("among the labelled players is both better and younger.")
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for k, l in ipairs(front) do parts[k] = tostring(l.i - 1) end
print('{"front": [' .. table.concat(parts, ", ") .. ']}')
