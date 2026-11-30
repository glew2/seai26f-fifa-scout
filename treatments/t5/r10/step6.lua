-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A future star = an unusually good young player: high OVR+ and low
-- Age-, the same two goals as steps 1 and 4.
-- 1. Spend the 50 labels on a spread of players: k-means (k = 50) on
--    the free columns, then buy the pool player nearest each centroid.
-- 2. Fit two ridge regressions on the free stats, one for OVR and one
--    for Age, each with lambda chosen by exact leave-one-out error.
-- 3. Score every pool player by d2h (distance to heaven) over the two
--    goals. Bought players use their true goals; the rest use the
--    predicted goals. The best 10% of the pool are the "stars".
-- 4. Search for rules a scout can use by hand: at most 3 conditions,
--    each "free column <= or >= whole number", and all must hold.
--    A beam search keeps the best partial rules. Rules are scored by
--    F1 against the stars, and a rule must cover at least 10 players.
--    A longer rule must gain at least 0.01 F1 over a shorter one.
-- 5. Check the rule on the 50 players we labelled (true goals).
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local BUDGET  = 50
local TOP     = 0.10
local MAXC    = 3
local BEAM    = 12
local MINCOV  = 10
local GAIN    = 0.01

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
    labelled[#labelled + 1] = {i = bi, row = pool[bi],
                               ovr = g["OVR+"], age = g["Age-"]}
  end
end
print(("labelled %d pool players, spent %d of %d"):format(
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

local ovrNum, ageNum = ezr.adds(Yovr), ezr.adds(Yage)
local function d2h(ovr, age)
  local a = 1 - ovrNum:norm(ovr)
  local b = ageNum:norm(age)
  return math.sqrt((a * a + b * b) / 2)
end

-- score the pool, mark the stars -------------------------------------
local known = {}
for _, l in ipairs(labelled) do known[l.i] = l end
local score = {}
for i, r in ipairs(pool) do
  local l = known[i]
  if l then score[i] = d2h(l.ovr, l.age)
  else
    local f = features(r)
    score[i] = d2h(predOvr(f), predAge(f))
  end
end
local ss = ezr.sorted(score)
local cut = ss[math.max(1, math.floor(TOP * #ss))]
local star, nstar = {}, 0
for i = 1, #pool do
  star[i] = score[i] <= cut
  if star[i] then nstar = nstar + 1 end
end
print(("\nstars: best %d%% of pool by d2h (d2h <= %.3f): %d players"):format(
  TOP * 100, cut, nstar))

-- candidate conditions -------------------------------------------------
local conds = {}
for _, j in ipairs(xs) do
  local vals = {}
  for _, r in ipairs(pool) do if num(r[j]) then vals[#vals + 1] = r[j] end end
  table.sort(vals)
  local seenT = {}
  if #vals > 0 then
    for q = 1, 19 do
      local v = vals[math.max(1, math.floor(q / 20 * #vals))]
      local t = math.floor(v + 0.5)
      if not seenT[t] then
        seenT[t] = true
        for _, op in ipairs({"<=", ">="}) do
          local mask = {}
          for i, r in ipairs(pool) do
            local x = r[j]
            mask[i] = num(x) and ((op == "<=" and x <= t) or
                                  (op == ">=" and x >= t)) or false
          end
          conds[#conds + 1] = {j = j, name = header[j], op = op, t = t,
                               mask = mask}
        end
      end
    end
  end
end
print(("candidate conditions: %d"):format(#conds))

-- beam search -----------------------------------------------------------
local function evalRule(rows)
  local tp = 0
  for _, i in ipairs(rows) do if star[i] then tp = tp + 1 end end
  local cov = #rows
  local f1 = (cov + nstar) > 0 and 2 * tp / (cov + nstar) or 0
  return f1, tp, cov
end

local allRows = {}
for i = 1, #pool do allRows[i] = i end

local beam = {{conds = {}, rows = allRows, f1 = 0, key = ""}}
local bestRule = nil
for depth = 1, MAXC do
  local cand, seenK = {}, {}
  for _, b in ipairs(beam) do
    local used = {}
    for _, c in ipairs(b.conds) do used[c.j] = true end
    for ci, c in ipairs(conds) do
      if not used[c.j] then
        local rows = {}
        for _, i in ipairs(b.rows) do
          if c.mask[i] then rows[#rows + 1] = i end
        end
        if #rows >= MINCOV then
          local cs = {}
          for _, x in ipairs(b.conds) do cs[#cs + 1] = x end
          cs[#cs + 1] = c
          local ks = {}
          for _, x in ipairs(cs) do ks[#ks + 1] = x.name .. x.op .. x.t end
          table.sort(ks)
          local key = table.concat(ks, "&")
          if not seenK[key] then
            seenK[key] = true
            local f1, tp, cov = evalRule(rows)
            cand[#cand + 1] = {conds = cs, rows = rows, f1 = f1,
                               tp = tp, cov = cov, key = key}
          end
        end
      end
    end
  end
  table.sort(cand, function(a, b)
    if a.f1 ~= b.f1 then return a.f1 > b.f1 end
    return a.key < b.key end)
  if #cand == 0 then break end
  local top = cand[1]
  if not bestRule or top.f1 >= bestRule.f1 + GAIN then bestRule = top end
  print(("  best %d-condition rule: F1 %.3f (covers %d, %d stars)"):format(
    depth, top.f1, top.cov, top.tp))
  beam = {}
  for k = 1, math.min(BEAM, #cand) do beam[k] = cand[k] end
end

-- report --------------------------------------------------------------
-- order conditions by how much each one alone matters (single-cond F1)
local rule = bestRule.conds
print("\nrule of thumb for spotting a future star (all must hold):")
for k, c in ipairs(rule) do
  print(("  %d. %s %s %d"):format(k, c.name, c.op, c.t))
end
local prec = bestRule.tp / math.max(1, bestRule.cov)
print(("on the pool: covers %d players, %d of them stars (precision %.0f%%, recall %.0f%%, base rate %.0f%%)"):format(
  bestRule.cov, bestRule.tp, 100 * prec,
  100 * bestRule.tp / math.max(1, nstar), 100 * nstar / #pool))

-- check on the labelled players (true goals) --------------------------
local function holds(r)
  for _, c in ipairs(rule) do
    local x = r[c.j]
    if not num(x) then return false end
    if c.op == "<=" and not (x <= c.t) then return false end
    if c.op == ">=" and not (x >= c.t) then return false end
  end
  return true
end
local inO, inA, outO, outA = {}, {}, {}, {}
for _, l in ipairs(labelled) do
  if holds(l.row) then inO[#inO + 1] = l.ovr; inA[#inA + 1] = l.age
  else outO[#outO + 1] = l.ovr; outA[#outA + 1] = l.age end
end
local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0
end
print(("\ncheck on %d labelled players (true goals):"):format(#labelled))
print(("  rule holds: %2d players, mean OVR %.1f, mean Age %.1f"):format(
  #inO, mean(inO), mean(inA)))
print(("  rule fails: %2d players, mean OVR %.1f, mean Age %.1f"):format(
  #outO, mean(outO), mean(outA)))
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for k, c in ipairs(rule) do
  parts[k] = ('["%s", "%s", %d]'):format(c.name, c.op, c.t)
end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
