-- step2.lua : "Guess a player's overall rating from his stats"
-- Plan: pick 50 diverse players (k-means++ style seeding over a compact
-- feature space), buy their OVR+ from the oracle, fit ridge regression and
-- kNN, choose (by leave-one-out error) ridge / kNN / blend, then guess
-- OVR+ for the 200 new players in guess_reports.csv.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local GUESS  = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

-- 1. load ------------------------------------------------------------
local function load(file)
  local rows, names = {}, nil
  for r in ezr.csv(file) do
    if not names then names = r else rows[#rows+1] = r end end
  return names, rows end

local names, pool  = load(FILE)
local gnames, news = load(GUESS)

local function colAt(nm, hdr)
  for j, s in ipairs(hdr or names) do if s == nm then return j end end
  error("no column " .. nm) end

local FACE = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK   = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local MISC = {"Reactions","Composure","Ball Control","Skill moves","Weak foot"}

-- column means (for imputing any "?" in free columns)
local colmean = {}
local function meanOf(nm)
  if colmean[nm] then return colmean[nm] end
  local s, n, j = 0, 0, colAt(nm)
  for _, r in ipairs(pool) do
    if type(r[j]) == "number" then s, n = s + r[j], n + 1 end end
  colmean[nm] = n > 0 and s / n or 0
  return colmean[nm] end

local function getter(hdr)
  local at = {}
  return function(r, nm)
    at[nm] = at[nm] or colAt(nm, hdr)
    local v = r[at[nm]]
    if type(v) ~= "number" then return meanOf(nm) end
    return v end end

local gp, gn = getter(names), getter(gnames)

-- 2. features ----------------------------------------------------------
local function feats(r, get)
  local f = {}
  for _, nm in ipairs(FACE) do f[#f+1] = get(r, nm) end
  table.sort(f, function(a, b) return a > b end)
  local top1 = f[1]
  local top2 = (f[1] + f[2]) / 2
  local top3 = (f[1] + f[2] + f[3]) / 3
  local all6 = (f[1]+f[2]+f[3]+f[4]+f[5]+f[6]) / 6
  local gk = 0
  for _, nm in ipairs(GK) do gk = gk + get(r, nm) end
  gk = gk / #GK
  local out = {top1, top2, top3, all6, gk}
  for _, nm in ipairs(MISC) do out[#out+1] = get(r, nm) end
  return out end

local XP, XN = {}, {}
for i, r in ipairs(pool) do XP[i] = feats(r, gp) end
for i, r in ipairs(news) do XN[i] = feats(r, gn) end
local D = #XP[1]

-- standardize over everything we can see for free
local mu, sd = {}, {}
for d = 1, D do
  local s, n = 0, 0
  for _, x in ipairs(XP) do s, n = s + x[d], n + 1 end
  for _, x in ipairs(XN) do s, n = s + x[d], n + 1 end
  mu[d] = s / n
  local v = 0
  for _, x in ipairs(XP) do v = v + (x[d]-mu[d])^2 end
  for _, x in ipairs(XN) do v = v + (x[d]-mu[d])^2 end
  sd[d] = math.sqrt(v / (n - 1)) + 1e-9 end
local function z(x)
  local o = {}
  for d = 1, D do o[d] = (x[d] - mu[d]) / sd[d] end
  return o end
local ZP, ZN = {}, {}
for i, x in ipairs(XP) do ZP[i] = z(x) end
for i, x in ipairs(XN) do ZN[i] = z(x) end

local function dist2(a, b)
  local s = 0
  for d = 1, D do s = s + (a[d] - b[d])^2 end
  return s end

-- 3. choose whom to label: k-means++ seeding (diverse, not just outliers)
local chosen, isChosen = {}, {}
local near = {}
local first = ezr.rand(#ZP)
chosen[1], isChosen[first] = first, true
for i = 1, #ZP do near[i] = dist2(ZP[i], ZP[first]) end
while #chosen < BUDGET do
  local tot = 0
  for i = 1, #ZP do if not isChosen[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, #ZP do
    if not isChosen[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = #ZP, 1, -1 do if not isChosen[i] then pick = i; break end end end
  chosen[#chosen+1], isChosen[pick] = pick, true
  for i = 1, #ZP do
    local d = dist2(ZP[i], ZP[pick])
    if d < near[i] then near[i] = d end end end

local LX, LY = {}, {}
for _, i in ipairs(chosen) do
  local g = oracle.label(i - 1)          -- oracle rows are 0-based
  LX[#LX+1], LY[#LY+1] = ZP[i], g["OVR+"] end
print(("loaded %d players, %d new to guess; labelled %d (oracle spent %d)")
  :format(#pool, #news, #LX, oracle.spent()))

-- 4. models ------------------------------------------------------------
local function solve(A, b)              -- Gaussian elimination, pivoting
  local n = #b
  for c = 1, n do
    local p = c
    for r = c + 1, n do if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
    local piv = A[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c + 1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, n do A[r][k] = A[r][k] - f * A[c][k] end
        b[r] = b[r] - f * b[c] end end end
  local x = {}
  for r = n, 1, -1 do
    local s = b[r]
    for k = r + 1, n do s = s - A[r][k] * x[k] end
    local piv = A[r][r]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[r] = s / piv end
  return x end

local function ridgeFit(X, Y, lam)
  local n = #X
  local my = 0; for _, y in ipairs(Y) do my = my + y end; my = my / n
  local mx = {}
  for d = 1, D do
    local s = 0; for _, x in ipairs(X) do s = s + x[d] end; mx[d] = s / n end
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0
    for q = 1, D do
      local s = 0
      for k = 1, n do s = s + (X[k][p]-mx[p]) * (X[k][q]-mx[q]) end
      A[p][q] = s + (p == q and lam or 0) end
    for k = 1, n do b[p] = b[p] + (X[k][p]-mx[p]) * (Y[k]-my) end end
  local w = solve(A, b)
  return function(x)
    local s = my
    for d = 1, D do s = s + w[d] * (x[d] - mx[d]) end
    return s end end

local function knnFit(X, Y, k)
  return function(x)
    local t = {}
    for j, xx in ipairs(X) do t[#t+1] = {dist2(x, xx), Y[j]} end
    table.sort(t, function(a, b) return a[1] < b[1] end)
    local sw, sy = 0, 0
    for j = 1, math.min(k, #t) do
      local w = 1 / (math.sqrt(t[j][1]) + 1e-6)
      sw, sy = sw + w, sy + w * t[j][2] end
    return sy / sw end end

local function loo(make)
  local err = 0
  for i = 1, #LX do
    local X, Y = {}, {}
    for j = 1, #LX do if j ~= i then X[#X+1], Y[#Y+1] = LX[j], LY[j] end end
    err = err + math.abs(make(X, Y)(LX[i]) - LY[i]) end
  return err / #LX end

-- tune ridge lambda and k by leave-one-out
local bestLam, bestLamErr = 1, math.huge
for _, lam in ipairs{0.1, 0.3, 1, 3, 10, 30, 100} do
  local e = loo(function(X, Y) return ridgeFit(X, Y, lam) end)
  print(("  ridge lambda=%-5s LOO MAE=%.2f"):format(tostring(lam), e))
  if e < bestLamErr then bestLam, bestLamErr = lam, e end end
local bestK, bestKErr = 3, math.huge
for _, k in ipairs{1, 2, 3, 5, 8} do
  local e = loo(function(X, Y) return knnFit(X, Y, k) end)
  print(("  kNN   k=%-10d LOO MAE=%.2f"):format(k, e))
  if e < bestKErr then bestK, bestKErr = k, e end end
local blendErr = loo(function(X, Y)
  local r, kn = ridgeFit(X, Y, bestLam), knnFit(X, Y, bestK)
  return function(x) return 0.7 * r(x) + 0.3 * kn(x) end end)
print(("  blend 0.7*ridge+0.3*kNN  LOO MAE=%.2f"):format(blendErr))

local ridge = ridgeFit(LX, LY, bestLam)
local knn   = knnFit(LX, LY, bestK)
local model, which
if bestLamErr <= bestKErr and bestLamErr <= blendErr then
  model, which = ridge, ("ridge(lambda=%s)"):format(tostring(bestLam))
elseif bestKErr <= blendErr then
  model, which = knn, ("kNN(k=%d)"):format(bestK)
else
  model, which = function(x) return 0.7 * ridge(x) + 0.3 * knn(x) end, "blend"
end
print(("chosen model: %s (LOO MAE %.2f)"):format(which,
  math.min(bestLamErr, bestKErr, blendErr)))

-- 5. guess -------------------------------------------------------------
local lo, hi = math.huge, -math.huge
for _, y in ipairs(LY) do lo, hi = math.min(lo, y), math.max(hi, y) end
local guesses = {}
for i, x in ipairs(ZN) do
  local g = model(x)
  g = math.max(lo - 10, math.min(hi + 10, g))
  g = math.max(1, math.min(99, g))
  guesses[i] = math.floor(g * 10 + 0.5) / 10 end

print("\nFirst 10 guesses (row, PAC SHO PAS DRI DEF PHY -> OVR guess):")
for i = 1, math.min(10, #news) do
  local r = news[i]
  print(("%4d  %3s %3s %3s %3s %3s %3s -> %5.1f"):format(i - 1,
    tostring(gn(r,"PAC")), tostring(gn(r,"SHO")), tostring(gn(r,"PAS")),
    tostring(gn(r,"DRI")), tostring(gn(r,"DEF")), tostring(gn(r,"PHY")),
    guesses[i])) end
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

local strs = {}
for i, g in ipairs(guesses) do strs[i] = tostring(g) end
print('{"guesses": [' .. table.concat(strs, ", ") .. ']}')
