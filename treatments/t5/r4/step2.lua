-- step2.lua: "Guess a player's overall rating from his stats"
-- Plan: spend <=50 labels on a spread-out sample of players (k-means
-- centres over the free columns of BOTH files, so the sample covers
-- the players we must guess). Then fit ridge regression and kNN on
-- the labelled players, pick the best by leave-one-out error, and
-- guess OVR+ for every row of guess_reports.csv.
local ezr    = require"ezr"
local oracle = require"oracle"

local TRAIN  = "../../../data/scout1000.csv"
local GUESS  = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

local function load(path)
  local header, rows = nil, {}
  for r in ezr.csv(path) do
    if not header then header = r else rows[#rows+1] = r end end
  return header, rows end

local header, trows = load(TRAIN)
local _, grows      = load(GUESS)

-- free columns, plus the six headline stats and keeper stats
local xat, at = {}, {}
for j, name in ipairs(header) do
  at[name] = j
  if not tostring(name):find"[+-]$" then xat[#xat+1] = j end end
local MAIN = {}
for _, n in ipairs{"PAC","SHO","PAS","DRI","DEF","PHY"} do
  if at[n] then MAIN[#MAIN+1] = at[n] end end
local GK = {}
for _, n in ipairs{"GK Diving","GK Handling","GK Kicking",
                   "GK Positioning","GK Reflexes"} do
  if at[n] then GK[#GK+1] = at[n] end end

-- column means (for any missing cells)
local cmu = {}
for _, j in ipairs(xat) do
  local s, n = 0, 0
  for _, rows in ipairs{trows, grows} do
    for _, r in ipairs(rows) do
      if type(r[j]) == "number" then s, n = s + r[j], n + 1 end end end
  cmu[j] = n > 0 and s / n or 0 end

local function num(r, j)
  return type(r[j]) == "number" and r[j] or cmu[j] end

local function feat(r)
  local v = {}
  for _, j in ipairs(xat) do v[#v+1] = num(r, j) end
  local m = {}
  for _, j in ipairs(MAIN) do m[#m+1] = num(r, j) end
  table.sort(m, function(a, b) return a > b end)
  if #m >= 3 then
    v[#v+1] = m[1]
    v[#v+1] = (m[1] + m[2]) / 2
    v[#v+1] = (m[1] + m[2] + m[3]) / 3
    local s = 0; for _, x in ipairs(m) do s = s + x end
    v[#v+1] = s / #m end
  if #GK > 0 then
    local s = 0; for _, j in ipairs(GK) do s = s + num(r, j) end
    v[#v+1] = s / #GK end
  return v end

local TF, GF = {}, {}
for i, r in ipairs(trows) do TF[i] = feat(r) end
for i, r in ipairs(grows) do GF[i] = feat(r) end
local D = #TF[1]

-- z-score over both files
local mu, sd = {}, {}
for d = 1, D do
  local s, n = 0, 0
  for _, F in ipairs{TF, GF} do
    for _, v in ipairs(F) do s, n = s + v[d], n + 1 end end
  mu[d] = s / n
  local q = 0
  for _, F in ipairs{TF, GF} do
    for _, v in ipairs(F) do q = q + (v[d] - mu[d])^2 end end
  sd[d] = math.sqrt(q / math.max(1, n - 1))
  if sd[d] < 1e-9 then sd[d] = 1 end end
local function z(F)
  for _, v in ipairs(F) do
    for d = 1, D do v[d] = (v[d] - mu[d]) / sd[d] end end end
z(TF); z(GF)

local function d2(a, b)
  local s = 0
  for d = 1, D do local e = a[d] - b[d]; s = s + e * e end
  return s end

print(("loaded %d players to learn from, %d to guess, %d features")
  :format(#TF, #GF, D))

-- 1. choose whom to label: k-means (k=BUDGET) over all rows
local ALL = {}
for _, v in ipairs(TF) do ALL[#ALL+1] = v end
for _, v in ipairs(GF) do ALL[#ALL+1] = v end

local K = BUDGET
local cent = {}
do -- k-means++ seeding
  local first = ALL[ezr.rand(#ALL)]
  local c = {}; for d = 1, D do c[d] = first[d] end
  cent[1] = c
  local best = {}
  for i, v in ipairs(ALL) do best[i] = d2(v, c) end
  while #cent < K do
    local tot = 0
    for i = 1, #ALL do tot = tot + best[i] end
    local r, pick = ezr.rand() * tot, #ALL
    for i = 1, #ALL do
      r = r - best[i]
      if r <= 0 then pick = i; break end end
    c = {}; for d = 1, D do c[d] = ALL[pick][d] end
    cent[#cent+1] = c
    for i, v in ipairs(ALL) do best[i] = math.min(best[i], d2(v, c)) end
  end end

local assign = {}
for _ = 1, 12 do
  for i, v in ipairs(ALL) do
    local bk, bd = 1, math.huge
    for k = 1, K do
      local dd = d2(v, cent[k])
      if dd < bd then bk, bd = k, dd end end
    assign[i] = bk end
  local sums, ns = {}, {}
  for k = 1, K do
    ns[k] = 0; sums[k] = {}
    for d = 1, D do sums[k][d] = 0 end end
  for i, v in ipairs(ALL) do
    local k = assign[i]; ns[k] = ns[k] + 1
    for d = 1, D do sums[k][d] = sums[k][d] + v[d] end end
  for k = 1, K do
    if ns[k] > 0 then
      for d = 1, D do cent[k][d] = sums[k][d] / ns[k] end end end end

local chosen, taken = {}, {}
for k = 1, K do -- labellable row nearest each centre
  local bi, bd = nil, math.huge
  for i, v in ipairs(TF) do
    if not taken[i] then
      local dd = d2(v, cent[k])
      if dd < bd then bi, bd = i, dd end end end
  if bi then taken[bi] = true; chosen[#chosen+1] = bi end end
while #chosen < BUDGET and #chosen < #TF do -- top up: farthest point
  local bi, bd = nil, -1
  for i, v in ipairs(TF) do
    if not taken[i] then
      local m = math.huge
      for _, c in ipairs(chosen) do m = math.min(m, d2(v, TF[c])) end
      if m > bd then bi, bd = i, m end end end
  taken[bi] = true; chosen[#chosen+1] = bi end

-- 2. buy the labels
local LX, LY = {}, {}
for _, i in ipairs(chosen) do
  local y = oracle.label(i - 1)["OVR+"]
  LX[#LX+1] = TF[i]; LY[#LY+1] = y end
assert(oracle.spent() <= BUDGET, "over budget")
print(("labels spent: %d"):format(oracle.spent()))
local ys = ezr.adds(LY)
print(("labelled OVR: mean %.1f, sd %.1f"):format(ys.mu, ys:div()))

-- 3. learners
local function solve(A, b, n) -- gaussian elimination, partial pivot
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12; A[c][c] = piv end
    for r = c + 1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, n do A[r][k] = A[r][k] - f * A[c][k] end
        b[r] = b[r] - f * b[c] end end end
  local w = {}
  for c = n, 1, -1 do
    local s = b[c]
    for k = c + 1, n do s = s - A[c][k] * w[k] end
    w[c] = s / A[c][c] end
  return w end

local function ridge(X, Y, lam) -- returns predictor
  local n = D + 1
  local A, b = {}, {}
  for r = 1, n do
    A[r] = {}; b[r] = 0
    for c = 1, n do A[r][c] = 0 end end
  for i, v in ipairs(X) do
    local x = {1}
    for d = 1, D do x[d+1] = v[d] end
    for r = 1, n do
      b[r] = b[r] + x[r] * Y[i]
      local xr = x[r]
      for c = 1, n do A[r][c] = A[r][c] + xr * x[c] end end end
  for r = 2, n do A[r][r] = A[r][r] + lam end
  A[1][1] = A[1][1] + 1e-6
  local w = solve(A, b, n)
  return function(v)
    local s = w[1]
    for d = 1, D do s = s + w[d+1] * v[d] end
    return s end end

local function knn(X, Y, k)
  return function(v)
    local t = {}
    for i, u in ipairs(X) do t[#t+1] = {d2(u, v), Y[i]} end
    table.sort(t, function(a, b) return a[1] < b[1] end)
    local s, ws = 0, 0
    for j = 1, math.min(k, #t) do
      local w = 1 / (math.sqrt(t[j][1]) + 1e-6)
      s, ws = s + w * t[j][2], ws + w end
    return s / ws end end

local function loo(make) -- mean abs error, leave one out
  local err, preds = 0, {}
  for i = 1, #LX do
    local X, Y = {}, {}
    for j = 1, #LX do
      if j ~= i then X[#X+1] = LX[j]; Y[#Y+1] = LY[j] end end
    preds[i] = make(X, Y)(LX[i])
    err = err + math.abs(preds[i] - LY[i]) end
  return err / #LX, preds end

local cands = {}
for _, lam in ipairs{0.1, 1, 3, 10, 30, 100, 300} do
  cands[#cands+1] = {name = "ridge lambda=" .. lam,
    make = function(X, Y) return ridge(X, Y, lam) end} end
for _, k in ipairs{1, 3, 5, 7} do
  cands[#cands+1] = {name = "knn k=" .. k,
    make = function(X, Y) return knn(X, Y, k) end} end

print("\nleave-one-out mean abs error on the labelled players:")
local bestR, bestK
for _, c in ipairs(cands) do
  c.err, c.preds = loo(c.make)
  print(("  %-20s %6.2f"):format(c.name, c.err))
  if c.name:find"^ridge" then
    if not bestR or c.err < bestR.err then bestR = c end
  elseif not bestK or c.err < bestK.err then bestK = c end end

-- blend of best ridge and best knn
local blendErr = 0
for i = 1, #LX do
  blendErr = blendErr +
    math.abs((bestR.preds[i] + bestK.preds[i]) / 2 - LY[i]) end
blendErr = blendErr / #LX
print(("  %-20s %6.2f"):format("blend(best two)", blendErr))

local predict, which
local winner = bestR.err <= bestK.err and bestR or bestK
if blendErr < winner.err then
  local r, k = bestR.make(LX, LY), bestK.make(LX, LY)
  predict = function(v) return (r(v) + k(v)) / 2 end
  which = "blend of " .. bestR.name .. " + " .. bestK.name
else
  predict = winner.make(LX, LY); which = winner.name end
print("chosen model: " .. which)

-- 4. guess
local lo, hi = math.huge, -math.huge
for _, y in ipairs(LY) do lo, hi = math.min(lo, y), math.max(hi, y) end
local guesses = {}
for i, v in ipairs(GF) do
  local g = predict(v)
  g = math.max(lo - 5, math.min(hi + 5, g)) -- no wild extrapolation
  guesses[i] = math.floor(g * 100 + 0.5) / 100 end

print("\nfirst 10 guesses:")
for i = 1, math.min(10, #guesses) do
  print(("  report row %3d -> OVR %.2f"):format(i - 1, guesses[i])) end
local gs = ezr.adds(guesses)
print(("guessed %d players: mean OVR %.1f, sd %.1f")
  :format(#guesses, gs.mu, gs:div()))

local out = {}
for _, g in ipairs(guesses) do out[#out+1] = tostring(g) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
