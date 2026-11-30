-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Good player = unusually good young player: high OVR+ and low Age-,
-- scored by d2h (distance to heaven, 0 = best), as in steps 1, 4, 6.
-- Plan (50 labels in all):
-- 1. Random arm: buy 20 players chosen at random. They show what
--    "picking at random" gets you. They also train the model.
-- 2. Spread: buy 20 more with k-means (k = 20) on the free columns,
--    taking the pool player nearest each centroid.
-- 3. Our method: fit ridge regressions for OVR and Age on the 40
--    labels, with lambda picked by exact leave-one-out error. Predict
--    d2h for every unlabelled player and buy the 10 best guesses.
--    These 10 are the method's picks.
-- 4. Compare the picks' true d2h with the random arm:
--    a. median d2h, and mean OVR / Age;
--    b. ezr's `same` test (cohen + cliffs + ks);
--    c. a bootstrap: how often 10 random players do at least as well.
--    Verdict "yes" only if the picks' median is better and the two
--    groups are not statistically the same.
-- d2h is normalized with the random arm's goal stats, since that is an
-- unbiased sample of the pool.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local NRAND  = 20
local SPREAD = 20
local NPICK  = 10
local BOOTS  = 2000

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
local function buy(i, arm)
  if known[i] or oracle.spent() >= BUDGET then return nil end
  local g = oracle.label(i - 1)
  local l = {i = i, row = pool[i], ovr = g["OVR+"], age = g["Age-"], arm = arm}
  labelled[#labelled + 1] = l
  known[i] = l
  return l
end

-- 1. random arm -------------------------------------------------------
local ids = {}
for i = 1, #pool do ids[i] = i end
local randArm = {}
for _, i in ipairs(ezr.some(ids, NRAND)) do
  local l = buy(i, "random")
  if l then randArm[#randArm + 1] = l end
end
print(("random arm: bought %d players at random (spent %d of %d)"):format(
  #randArm, oracle.spent(), BUDGET))

-- 2. k-means spread -----------------------------------------------------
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
while #cents < K do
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
  if bi then buy(bi, "spread") end
end
print(("spread: labelled %d players in all (spent %d of %d)"):format(
  #labelled, oracle.spent(), BUDGET))

-- 3. ridge models ---------------------------------------------------------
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
  print(("  %-4s ridge (n=%d): lambda %.2f, leave-one-out MAE %.2f"):format(
    name, n, bestL, bestE))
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
print("\nmodels learned from the 40 labels:")
local predOvr = fitFor(Yovr, "OVR")
local predAge = fitFor(Yage, "Age")

-- d2h normalized on the random arm (an unbiased look at the pool)
local rO, rA = {}, {}
for k, l in ipairs(randArm) do rO[k], rA[k] = l.ovr, l.age end
local ovrNum, ageNum = ezr.adds(rO), ezr.adds(rA)
local function d2h(ovr, age)
  local a = 1 - ovrNum:norm(ovr)
  local b = ageNum:norm(age)
  return math.sqrt((a * a + b * b) / 2)
end

-- our method: buy the best predicted unlabelled players
local cand = {}
for i = 1, #pool do
  if not known[i] then
    local o, a = predOvr(F[i]), predAge(F[i])
    cand[#cand + 1] = {i = i, o = o, a = a, s = d2h(o, a)}
  end
end
table.sort(cand, function(x, y)
  if x.s ~= y.s then return x.s < y.s end
  return x.i < y.i end)

local picks = {}
print("\nour method's picks (bought now, true goals revealed):")
print(("  %4s %6s %7s %7s %5s %5s %6s"):format(
  "#", "row", "predOVR", "predAge", "OVR", "Age", "d2h"))
for k = 1, math.min(NPICK, #cand) do
  local c = cand[k]
  local l = buy(c.i, "method")
  if l then
    picks[#picks + 1] = l
    print(("  %4d %6d %7.1f %7.1f %5s %5s %6.3f%s"):format(
      #picks, c.i - 1, c.o, c.a, tostring(l.ovr), tostring(l.age),
      d2h(l.ovr, l.age), isGK(l.row) and "  (GK)" or ""))
  end
end
print(("spent %d of %d"):format(oracle.spent(), BUDGET))

-- 4. compare ----------------------------------------------------------------
local function median(t)
  local s = ezr.sorted(t)
  if #s == 0 then return 0 end
  if #s % 2 == 1 then return s[(#s + 1) / 2] end
  return (s[#s / 2] + s[#s / 2 + 1]) / 2
end
local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0
end

local mD, mO, mA = {}, {}, {}
for k, l in ipairs(picks) do
  mD[k], mO[k], mA[k] = d2h(l.ovr, l.age), l.ovr, l.age
end
local rD = {}
for k, l in ipairs(randArm) do rD[k] = d2h(l.ovr, l.age) end

print("\nmethod vs random (true goals; d2h: lower is better):")
print(("  %-8s %3s %8s %8s %8s %8s"):format(
  "group", "n", "medD2h", "meanD2h", "meanOVR", "meanAge"))
print(("  %-8s %3d %8.3f %8.3f %8.1f %8.1f"):format(
  "method", #mD, median(mD), mean(mD), mean(mO), mean(mA)))
print(("  %-8s %3d %8.3f %8.3f %8.1f %8.1f"):format(
  "random", #rD, median(rD), mean(rD), mean(rO), mean(rA)))

local ms, rs = ezr.sorted(mD), ezr.sorted(rD)
local differ, c, cl, k = false, 0, 0, 0
if #ms > 1 and #rs > 1 then
  c, cl, k = ezr.cohen(ms, rs), ezr.cliffs(ms, rs), ezr.ks(ms, rs)
  differ = not ezr.same(ms, rs)
end
print(("  cohen d %.2f, cliffs delta %.2f, ks %.2f -> %s"):format(
  c, cl, k, differ and "statistically different" or "statistically the same"))

-- bootstrap: 10 random players vs the method's 10
local mMean, wins = mean(mD), 0
for _ = 1, BOOTS do
  local s = 0
  for _ = 1, NPICK do s = s + rD[ezr.rand(#rD)] end
  if s / NPICK <= mMean then wins = wins + 1 end
end
local pval = wins / BOOTS
print(("  bootstrap: 10 random players did as well as the method in %.1f%% of %d tries"):format(
  100 * pval, BOOTS))

local yes = median(mD) < median(rD) and differ
print(("\nanswer: %s -- %s"):format(yes and "YES" or "NO",
  yes and "our scouting picks are clearly better (higher rated, younger) than random picks"
       or "no reliable evidence our method beats random picking"))
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for k2, l in ipairs(picks) do parts[k2] = tostring(l.i - 1) end
print(('{"verdict": "%s", "picks": [%s]}'):format(
  yes and "yes" or "no", table.concat(parts, ", ")))
