-- step2.lua : "Guess a player's overall rating from his stats"
-- Plan (at most 50 oracle labels):
--   1. Standardise the free columns of the 1,000 scout rows plus the
--      200 new reports. Add two summary features: the mean of each
--      player's best 3 face stats, and his best GK stat.
--   2. Run k-means (k=50) over all 1,200 players. For each centre,
--      buy the label of the nearest scout row. This spreads the labels
--      over the same space the new players live in.
--   3. Fit two models on the labelled rows: ridge regression (several
--      penalties) and an inverse-distance 3-nearest-neighbour model.
--      Score each one with leave-one-out mean absolute error, and keep
--      the best.
--   4. Use the chosen model to guess OVR+ for the 200 new players.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH  = "../../../data/scout1000.csv"
local GUESS = "../../../data/guess_reports.csv"
local K     = 50

ezr.srand(ezr.the.seed)

local function load(p)
  local header, rows = nil, {}
  for row in ezr.csv(p) do
    if not header then header = row else rows[#rows+1] = row end
  end
  return header, rows
end

local header, scout = load(PATH)
local _, reports    = load(GUESS)

-- The x columns are every column whose name does not end in + or -.
local xat = {}
local face, gk = {}, {}
local faceNames = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1}
for at, name in ipairs(header) do
  if not name:find"[+-]$" then
    xat[#xat+1] = at
    if faceNames[name] then face[#face+1] = at end
    if name:find"^GK" then gk[#gk+1] = at end
  end
end

-- Pool every player, so missing cells can be filled with the column mean.
local all = {}
for _, r in ipairs(scout)   do all[#all+1] = r end
for _, r in ipairs(reports) do all[#all+1] = r end

local colMean = {}
for _, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(all) do
    if type(r[at]) == "number" then s, n = s + r[at], n + 1 end
  end
  colMean[at] = n > 0 and s / n or 0
end
local function cell(r, at)
  local v = r[at]
  if type(v) == "number" then return v end
  return colMean[at]
end

-- Build each player's raw feature vector.
local function rawFeatures(r)
  local f = {}
  for _, at in ipairs(xat) do f[#f+1] = cell(r, at) end
  local fs = {}
  for _, at in ipairs(face) do fs[#fs+1] = cell(r, at) end
  table.sort(fs, function(a, b) return a > b end)
  local top = 0
  for j = 1, math.min(3, #fs) do top = top + fs[j] end
  f[#f+1] = #fs > 0 and top / math.min(3, #fs) or 0
  local g = -math.huge
  for _, at in ipairs(gk) do g = math.max(g, cell(r, at)) end
  f[#f+1] = #gk > 0 and g or 0
  return f
end

local raw = {}
for j, r in ipairs(all) do raw[j] = rawFeatures(r) end
local P = #raw[1]

-- Standardise each feature to a z-score.
local mu, sd = {}, {}
for c = 1, P do
  local s = 0
  for j = 1, #raw do s = s + raw[j][c] end
  mu[c] = s / #raw
  local v = 0
  for j = 1, #raw do v = v + (raw[j][c] - mu[c])^2 end
  sd[c] = math.sqrt(v / math.max(1, #raw - 1))
  if sd[c] < 1e-9 then sd[c] = 1 end
end
local Z = {}
for j = 1, #raw do
  local z = {}
  for c = 1, P do z[c] = (raw[j][c] - mu[c]) / sd[c] end
  Z[j] = z
end
local NS = #scout   -- Z[1..NS] are scout rows (row number j-1)

local function d2(a, b)
  local s = 0
  for c = 1, P do local d = a[c] - b[c]; s = s + d * d end
  return s
end

-- 2. k-means over all players, then label the scout row nearest each centre.
local idxs = {}
for j = 1, #Z do idxs[j] = j end
local cent = {}
for _, j in ipairs(ezr.some(idxs, K)) do cent[#cent+1] = ezr.copy(Z[j]) end
local assign = {}
for _ = 1, 12 do
  for j = 1, #Z do
    local best, bd = 1, math.huge
    for k = 1, #cent do
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = k, d end
    end
    assign[j] = best
  end
  for k = 1, #cent do
    local s, n = {}, 0
    for c = 1, P do s[c] = 0 end
    for j = 1, #Z do
      if assign[j] == k then
        n = n + 1
        for c = 1, P do s[c] = s[c] + Z[j][c] end
      end
    end
    if n > 0 then
      for c = 1, P do cent[k][c] = s[c] / n end
    end
  end
end

local chosen, taken = {}, {}
for k = 1, #cent do
  local best, bd = nil, math.huge
  for j = 1, NS do
    if not taken[j] then
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = j, d end
    end
  end
  if best and #chosen < 50 then taken[best] = true; chosen[#chosen+1] = best end
end

local X, Y = {}, {}
for _, j in ipairs(chosen) do
  local got = oracle.label(j - 1)
  X[#X+1] = Z[j]
  Y[#Y+1] = got["OVR+"]
end
print(("labelled %d players (spent=%d)"):format(#X, oracle.spent()))

-- 3a. Ridge regression, solved by Gaussian elimination.
local function solve(A, b, n)
  for i = 1, n do
    local piv = i
    for r = i + 1, n do
      if math.abs(A[r][i]) > math.abs(A[piv][i]) then piv = r end
    end
    A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
    local d = A[i][i]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    for r = i + 1, n do
      local f = A[r][i] / d
      if f ~= 0 then
        for c = i, n do A[r][c] = A[r][c] - f * A[i][c] end
        b[r] = b[r] - f * b[i]
      end
    end
  end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for c = i + 1, n do s = s - A[i][c] * w[c] end
    local d = A[i][i]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    w[i] = s / d
  end
  return w
end

local function ridgeFit(xs, ys, lambda)
  local n = #xs
  local xm, ym = {}, 0
  for c = 1, P do xm[c] = 0 end
  for i = 1, n do
    ym = ym + ys[i]
    for c = 1, P do xm[c] = xm[c] + xs[i][c] end
  end
  ym = ym / n
  for c = 1, P do xm[c] = xm[c] / n end
  local A, b = {}, {}
  for r = 1, P do
    A[r] = {}
    for c = 1, P do A[r][c] = 0 end
    A[r][r] = lambda
    b[r] = 0
  end
  for i = 1, n do
    local xc = {}
    for c = 1, P do xc[c] = xs[i][c] - xm[c] end
    local yc = ys[i] - ym
    for r = 1, P do
      local xr = xc[r]
      if xr ~= 0 then
        local Ar = A[r]
        for c = 1, P do Ar[c] = Ar[c] + xr * xc[c] end
        b[r] = b[r] + xr * yc
      end
    end
  end
  local w = solve(A, b, P)
  return function(z)
    local s = ym
    for c = 1, P do s = s + w[c] * (z[c] - xm[c]) end
    return s
  end
end

-- 3b. Inverse-distance 3-nearest neighbours.
local function knnFit(xs, ys)
  return function(z)
    local t = {}
    for i = 1, #xs do t[#t+1] = {d2(z, xs[i]), ys[i]} end
    table.sort(t, function(a, b) return a[1] < b[1] end)
    local s, w = 0, 0
    for i = 1, math.min(3, #t) do
      local wi = 1 / (math.sqrt(t[i][1]) + 1e-6)
      s, w = s + wi * t[i][2], w + wi
    end
    return s / w
  end
end

local function loo(fit)
  local err = 0
  for i = 1, #X do
    local xs, ys = {}, {}
    for j = 1, #X do
      if j ~= i then xs[#xs+1] = X[j]; ys[#ys+1] = Y[j] end
    end
    err = err + math.abs(fit(xs, ys)(X[i]) - Y[i])
  end
  return err / #X
end

print("\nleave-one-out mean absolute error:")
local bestName, bestErr, bestFit = nil, math.huge, nil
for _, lam in ipairs{0.3, 1, 3, 10, 30, 100, 300, 1000} do
  local fit = function(xs, ys) return ridgeFit(xs, ys, lam) end
  local e = loo(fit)
  print(("  ridge lambda=%-6s MAE=%.3f"):format(tostring(lam), e))
  if e < bestErr then bestName, bestErr, bestFit = "ridge " .. lam, e, fit end
end
do
  local e = loo(knnFit)
  print(("  knn k=3            MAE=%.3f"):format(e))
  if e < bestErr then bestName, bestErr, bestFit = "knn k=3", e, knnFit end
end
print(("chosen model: %s (LOO MAE %.3f)"):format(bestName, bestErr))

-- 4. Guess the new players, clamped to a plausible range.
local lo, hi = math.huge, -math.huge
for _, y in ipairs(Y) do lo, hi = math.min(lo, y), math.max(hi, y) end
lo, hi = lo - 10, hi + 10
local model = bestFit(X, Y)
local guesses = {}
for j = 1, #reports do
  local g = model(Z[NS + j])
  g = math.max(lo, math.min(hi, g))
  guesses[j] = math.floor(g * 100 + 0.5) / 100
end

print("\nfirst 10 guesses:")
for j = 1, math.min(10, #guesses) do
  print(("  report %3d  OVR ~ %6.2f"):format(j - 1, guesses[j]))
end

local out = {}
for j, g in ipairs(guesses) do out[j] = tostring(g) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
