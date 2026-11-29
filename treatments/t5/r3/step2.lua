-- step2.lua : "Guess a player's overall rating from his stats"
-- Strategy:
--   1) Build cheap features from the free columns. OVR is driven by a
--      player's best attributes, so the features are the top-3 mean of the
--      six face stats, the max face stat, the mean face stat, Reactions,
--      Composure and Ball Control.
--   2) Spend the 50 labels on a stratified spread of the 1000 players,
--      ordered by a proxy for OVR (the top-3 face mean). This covers the
--      whole rating range, which is what a regression needs.
--   3) Fit a ridge regression on the labelled players. Lambda is chosen by
--      leave-one-out cross-validation.
--   4) Predict OVR+ for the 200 players in guess_reports.csv.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local GPATH  = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local function load(path)
  local src = ezr.csv(path)
  local header = src()
  local rows = {}
  for r in src do rows[#rows+1] = r end
  return header, rows
end

local header, rows   = load(PATH)
local gheader, grows = load(GPATH)

local at = {}
for j, name in ipairs(header) do at[name] = j end
local gat = {}
for j, name in ipairs(gheader) do gat[name] = j end

-- column means over all players, used to impute any "?" in free columns
local NEED = {"PAC","SHO","PAS","DRI","DEF","PHY",
              "Reactions","Composure","Ball Control"}
local colmean = {}
for _, name in ipairs(NEED) do
  local s, n = 0, 0
  local function scan(rs, a)
    for _, r in ipairs(rs) do
      local v = r[a[name]]
      if type(v) == "number" then s, n = s + v, n + 1 end
    end
  end
  scan(rows, at); scan(grows, gat)
  colmean[name] = n > 0 and s / n or 0
end

local function get(r, a, name)
  local v = r[a[name]]
  if type(v) ~= "number" then v = colmean[name] end
  return v
end

local FACE = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local FNAMES = {"top3","max6","mean6","Reactions","Composure","BallCtrl"}

local function features(r, a)
  local f, s = {}, 0
  for _, n in ipairs(FACE) do
    local v = get(r, a, n)
    f[#f+1] = v
    s = s + v
  end
  table.sort(f, function(x, y) return x > y end)
  return { (f[1] + f[2] + f[3]) / 3, f[1], s / 6,
           get(r, a, "Reactions"), get(r, a, "Composure"),
           get(r, a, "Ball Control") }
end

---------------------------------------------------------------- choose whom to label
local order = {}
for i = 1, #rows do
  order[i] = { i = i - 1, proxy = features(rows[i], at)[1] }
end
table.sort(order, function(x, y)
  if x.proxy == y.proxy then return x.i < y.i end
  return x.proxy < y.proxy
end)

local chosen, seen = {}, {}
for k = 0, BUDGET - 1 do
  local pos = math.floor(k * (#order - 1) / (BUDGET - 1) + 0.5) + 1
  local i = order[pos].i
  if not seen[i] then seen[i] = true; chosen[#chosen+1] = i end
end

local X, Y = {}, {}
for _, i in ipairs(chosen) do
  local g = oracle.label(i)
  X[#X+1] = features(rows[i + 1], at)
  Y[#Y+1] = g["OVR+"]
end
print(("labels spent: %d"):format(oracle.spent()))

---------------------------------------------------------------- ridge regression
-- solve A x = b by Gaussian elimination with partial pivoting
local function solve(A, b)
  local n = #b
  local M = {}
  for r = 1, n do
    M[r] = {}
    for c = 1, n do M[r][c] = A[r][c] end
    M[r][n+1] = b[r]
  end
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(M[r][c]) > math.abs(M[p][c]) then p = r end
    end
    M[c], M[p] = M[p], M[c]
    local piv = M[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c + 1, n do
      local f = M[r][c] / piv
      for k = c, n + 1 do M[r][k] = M[r][k] - f * M[c][k] end
    end
  end
  local x = {}
  for r = n, 1, -1 do
    local s = M[r][n+1]
    for k = r + 1, n do s = s - M[r][k] * x[k] end
    local d = M[r][r]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    x[r] = s / d
  end
  return x
end

-- fit on the rows in idxs; returns a predictor
local function fit(idxs, lambda)
  local k = #X[1]
  local mu, sd = {}, {}
  for j = 1, k do
    local s = 0
    for _, i in ipairs(idxs) do s = s + X[i][j] end
    mu[j] = s / #idxs
    local v = 0
    for _, i in ipairs(idxs) do v = v + (X[i][j] - mu[j])^2 end
    sd[j] = math.sqrt(v / math.max(1, #idxs - 1))
    if sd[j] < 1e-9 then sd[j] = 1 end
  end
  local ym = 0
  for _, i in ipairs(idxs) do ym = ym + Y[i] end
  ym = ym / #idxs
  local A, b = {}, {}
  for r = 1, k do
    A[r] = {}
    for c = 1, k do A[r][c] = (r == c) and lambda or 0 end
    b[r] = 0
  end
  for _, i in ipairs(idxs) do
    local z = {}
    for j = 1, k do z[j] = (X[i][j] - mu[j]) / sd[j] end
    for r = 1, k do
      for c = 1, k do A[r][c] = A[r][c] + z[r] * z[c] end
      b[r] = b[r] + z[r] * (Y[i] - ym)
    end
  end
  local w = solve(A, b)
  return function(f)
    local y = ym
    for j = 1, k do y = y + w[j] * (f[j] - mu[j]) / sd[j] end
    return y
  end, w
end

local function loo(lambda)
  local err = 0
  for i = 1, #X do
    local idxs = {}
    for j = 1, #X do if j ~= i then idxs[#idxs+1] = j end end
    local f = fit(idxs, lambda)
    err = err + math.abs(f(X[i]) - Y[i])
  end
  return err / #X
end

print("\nleave-one-out mean abs error by ridge lambda:")
local bestL, bestE = 1, math.huge
for _, L in ipairs({0.01, 0.1, 0.3, 1, 3, 10, 30}) do
  local e = loo(L)
  print(("  lambda=%-5s MAE=%.3f"):format(tostring(L), e))
  if e < bestE then bestL, bestE = L, e end
end
print(("chosen lambda=%s (LOO MAE %.3f OVR points)"):format(tostring(bestL), bestE))

local all = {}
for i = 1, #X do all[i] = i end
local predict, w = fit(all, bestL)

print("\nstandardized weights:")
for j, n in ipairs(FNAMES) do print(("  %-10s %7.3f"):format(n, w[j])) end

local ylo, yhi = math.huge, -math.huge
for _, y in ipairs(Y) do ylo, yhi = math.min(ylo, y), math.max(yhi, y) end

---------------------------------------------------------------- guess
local guesses = {}
for _, r in ipairs(grows) do
  local g = predict(features(r, gat))
  g = math.max(ylo - 5, math.min(yhi + 5, g))
  guesses[#guesses+1] = math.floor(g * 10 + 0.5) / 10
end

print(("\nguessed OVR+ for %d new players; first 10:"):format(#guesses))
print(("%4s %5s %5s %5s %6s"):format("row", "top3", "max6", "Reac", "OVR?"))
for j = 1, math.min(10, #grows) do
  local f = features(grows[j], gat)
  print(("%4d %5.1f %5.0f %5.0f %6.1f"):format(j - 1, f[1], f[2], f[4], guesses[j]))
end

local strs = {}
for _, g in ipairs(guesses) do strs[#strs+1] = string.format("%.1f", g) end
print('{"guesses": [' .. table.concat(strs, ", ") .. ']}')
