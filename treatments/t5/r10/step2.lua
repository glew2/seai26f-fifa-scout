-- step2.lua: "Guess a player's overall rating from his stats"
-- 1. Cluster the pool and the new reports together, using only
--    the free columns. Run k-means with k = 50.
-- 2. Buy OVR for the pool player nearest each centroid. This
--    gives 50 labels spread across all player types, keepers
--    included.
-- 3. Fit a ridge regression on the free stats, plus a
--    goalkeeper flag and keeper x face-stat terms. Pick lambda
--    by exact leave-one-out error.
-- 4. Predict OVR for the 200 reports.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local GPATH  = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------
local function load(path)
  local src = ezr.csv(path)
  local header = src()
  local rows = {}
  for row in src do rows[#rows + 1] = row end
  return header, rows
end

local header, pool  = load(PATH)
local _,      guess = load(GPATH)
print(("pool: %d players; reports to guess: %d"):format(#pool, #guess))

local colAt, xs = {}, {}
for j, name in ipairs(header) do
  colAt[name] = j
  if not name:find"[+-]$" then xs[#xs + 1] = j end
end

-- column stats over every free cell we can see ---------------------
local all = {}
for _, r in ipairs(pool)  do all[#all + 1] = r end
for _, r in ipairs(guess) do all[#all + 1] = r end

local mu, sd = {}, {}
for _, j in ipairs(xs) do
  local n, s, s2 = 0, 0, 0
  for _, r in ipairs(all) do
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

-- goalkeepers: their face stats mirror their GK stats
local function isGK(r)
  local function eq(a, b)
    return type(r[a]) == "number" and type(r[b]) == "number"
           and math.abs(r[a] - r[b]) < 1e-9
  end
  local mirror = eq(colAt["GK Diving"], colAt["PAC"]) and
                 eq(colAt["GK Handling"], colAt["SHO"])
  local bc = r[colAt["Ball Control"]]
  local weak = type(bc) == "number" and bc < 40 and
               type(r[colAt["Def Awareness"]]) == "number" and
               r[colAt["Def Awareness"]] < 40
  return mirror or weak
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

-- k-means over pool+reports (free columns only) --------------------
local Z = {}
for i, r in ipairs(all) do
  local v = {}
  for k, j in ipairs(xs) do v[k] = z(r, j) end
  Z[i] = v
end
local D = #xs

local function d2(a, b)
  local s = 0
  for k = 1, D do local e = a[k] - b[k]; s = s + e * e end
  return s
end

local K = BUDGET
local cents = {}
cents[1] = Z[ezr.rand(#Z)]
local near = {}
for i = 1, #Z do near[i] = d2(Z[i], cents[1]) end
while #cents < K do          -- k-means++ seeding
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

local assign = {}
for _ = 1, 12 do
  for i = 1, #Z do
    local bi, bd = 1, math.huge
    for c = 1, K do
      local d = d2(Z[i], cents[c])
      if d < bd then bd, bi = d, c end
    end
    assign[i] = bi
  end
  local sums, ns = {}, {}
  for c = 1, K do
    sums[c], ns[c] = {}, 0
    for k = 1, D do sums[c][k] = 0 end
  end
  for i = 1, #Z do
    local c = assign[i]
    ns[c] = ns[c] + 1
    for k = 1, D do sums[c][k] = sums[c][k] + Z[i][k] end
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
  for i = 1, #pool do      -- pool rows are Z[1..#pool]
    if not picked[i] then
      local d = d2(Z[i], cents[c])
      if d < bd then bd, bi = d, i end
    end
  end
  if bi and oracle.spent() < BUDGET then
    picked[bi] = true
    local g = oracle.label(bi - 1)
    labelled[#labelled + 1] = {row = pool[bi], y = g["OVR+"], id = bi - 1}
  end
end

local ngk = 0
for _, l in ipairs(labelled) do if isGK(l.row) then ngk = ngk + 1 end end
print(("labelled %d players (%d keepers), spent %d of %d"):format(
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

local X, Y = {}, {}
for i, l in ipairs(labelled) do X[i] = features(l.row); Y[i] = l.y end
local n, p = #X, #X[1]

local XtX, XtY = {}, {}
for a = 1, p do
  XtX[a], XtY[a] = {}, 0
  for b = 1, p do XtX[a][b] = 0 end
end
for i = 1, n do
  local f = X[i]
  for a = 1, p do
    XtY[a] = XtY[a] + f[a] * Y[i]
    for b = 1, p do XtX[a][b] = XtX[a][b] + f[a] * f[b] end
  end
end

local function fit(lambda)
  local A = {}
  for a = 1, p do
    A[a] = {}
    for b = 1, p do A[a][b] = XtX[a][b] end
    A[a][a] = A[a][a] + (a == 1 and 1e-8 or lambda)
  end
  local inv = invert(A, p)
  local w = {}
  for a = 1, p do
    local s = 0
    for b = 1, p do s = s + inv[a][b] * XtY[b] end
    w[a] = s
  end
  local err = 0
  for i = 1, n do
    local f, pred, h = X[i], 0, 0
    for a = 1, p do pred = pred + w[a] * f[a] end
    for a = 1, p do
      local s = 0
      for b = 1, p do s = s + inv[a][b] * f[b] end
      h = h + f[a] * s
    end
    err = err + math.abs((Y[i] - pred) / math.max(1 - h, 1e-3))
  end
  return w, err / n
end

local bestW, bestL, bestE = nil, nil, math.huge
print("\nridge lambda -> leave-one-out MAE")
for _, lam in ipairs({0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300}) do
  local w, e = fit(lam)
  print(("  %7.2f  %6.3f"):format(lam, e))
  if e < bestE then bestW, bestL, bestE = w, lam, e end
end
print(("chosen lambda %.2f (LOO MAE %.2f OVR points)"):format(bestL, bestE))

-- guess the reports ---------------------------------------------------
local ylo, yhi = math.huge, -math.huge
for _, y in ipairs(Y) do ylo = math.min(ylo, y); yhi = math.max(yhi, y) end

local function predict(r)
  local f, s = features(r), 0
  for a = 1, p do s = s + bestW[a] * f[a] end
  s = math.max(ylo - 10, math.min(yhi + 10, s))
  s = math.max(1, math.min(99, s))
  return math.floor(s * 10 + 0.5) / 10
end

local out = {}
local s, lo, hi = 0, math.huge, -math.huge
for i, r in ipairs(guess) do
  out[i] = predict(r)
  s = s + out[i]
  lo, hi = math.min(lo, out[i]), math.max(hi, out[i])
end
print(("\nguessed %d reports: mean OVR %.1f, range %.1f..%.1f"):format(
  #out, s / math.max(#out, 1), lo, hi))
print("first 10 guesses (report row -> OVR):")
for i = 1, math.min(10, #out) do
  print(("  %4d  %5.1f%s"):format(i - 1, out[i], isGK(guess[i]) and "  (GK)" or ""))
end
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for i, v in ipairs(out) do parts[i] = tostring(v) end
print('{"guesses": [' .. table.concat(parts, ", ") .. ']}')
