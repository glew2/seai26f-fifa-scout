-- step10.lua : "Does our scouting method beat just picking players at random?"
-- Plan (at most 50 oracle labels, split between the two contestants):
--   1. RANDOM: label RAND=20 players drawn at random. This is the
--      honest baseline: what a scout gets by picking blind.
--   2. METHOD: our scouting method spends the other 30 labels. It
--      standardises the free columns, adds two summary features (mean
--      of the best 3 face stats, best GK stat), and fits ridge models
--      for OVR+ and Age- (penalty picked by leave-one-out MAE; Age is
--      dropped if it beats no mean-guess). It predicts every unlabelled
--      player's distance to heaven (d2h: high OVR, young), buys the
--      best-predicted ROUND players, refits, and repeats.
--   3. The method's answer = the best 10 labelled players by true d2h.
--   4. Every labelled player is scored by true d2h on one shared
--      normalisation. We compare:
--        a. the method's 10 picks vs the random sample (ezr's
--           cohen/cliffs/ks "same" test, medians),
--        b. the 30 players the method chose to look at vs the random
--           sample (does the method look in the right places?),
--        c. a resampling test: how often does a random team of 10,
--           drawn from the random sample, do as well as our picks?
--   5. Verdict "yes" only if the picks are better by more than noise
--      (not "same", lower median d2h) and random teams match them
--      less than 5% of the time.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local RAND   = 20
local ROUND  = 10
local PICKS  = 10
local BOOTS  = 2000

ezr.srand(ezr.the.seed)

-- Load data and build features.
local header, rows = nil, {}
for row in ezr.csv(PATH) do
  if not header then header = row else rows[#rows+1] = row end
end
local N = #rows

local xat, face, gk = {}, {}, {}
local faceNames = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1}
for at, name in ipairs(header) do
  if not name:find"[+-]$" then
    xat[#xat+1] = at
    if faceNames[name] then face[#face+1] = at end
    if name:find"^GK" then gk[#gk+1] = at end
  end
end

local colMean = {}
for _, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[at]) == "number" then s, n = s + r[at], n + 1 end
  end
  colMean[at] = n > 0 and s / n or 0
end
local function cell(r, at)
  local v = r[at]
  if type(v) == "number" then return v end
  return colMean[at]
end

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
for j, r in ipairs(rows) do raw[j] = rawFeatures(r) end
local P = #raw[1]

local mu, sd = {}, {}
for c = 1, P do
  local s = 0
  for j = 1, N do s = s + raw[j][c] end
  mu[c] = s / N
  local v = 0
  for j = 1, N do v = v + (raw[j][c] - mu[c])^2 end
  sd[c] = math.sqrt(v / math.max(1, N - 1))
  if sd[c] < 1e-9 then sd[c] = 1 end
end
local Z = {}
for j = 1, N do
  local z = {}
  for c = 1, P do z[c] = (raw[j][c] - mu[c]) / sd[c] end
  Z[j] = z
end

-- Labels, keyed by 1-based row index.
local labO, labA, labList, source = {}, {}, {}, {}
local function buy(j, who)
  if labO[j] ~= nil then return true end
  if oracle.spent() >= BUDGET then return false end
  local got = oracle.label(j - 1)
  if type(got["OVR+"]) == "number" and type(got["Age-"]) == "number" then
    labO[j], labA[j] = got["OVR+"], got["Age-"]
    labList[#labList+1] = j
    source[j] = who
  else
    labO[j], labA[j] = false, false
  end
  return true
end

-- 1. Random baseline.
local idxs = {}
for j = 1, N do idxs[j] = j end
for _, j in ipairs(ezr.some(idxs, RAND)) do buy(j, "random") end
print(("random baseline: labelled %d random players (spent=%d)")
      :format(#labList, oracle.spent()))

-- 2. Ridge machinery.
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
    A[r][r] = lambda; b[r] = 0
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

local function meanFit(_, ys)
  local s = 0
  for _, y in ipairs(ys) do s = s + y end
  local m = s / #ys
  return function() return m end
end

local function loo(fit, X, Y)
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

-- Best model for Y; second result says whether it beats the mean.
local function bestModel(X, Y)
  local base = loo(meanFit, X, Y)
  local bestLam, bestErr = nil, math.huge
  for _, lam in ipairs{1, 3, 10, 30, 100, 300, 1000} do
    local e = loo(function(xs, ys) return ridgeFit(xs, ys, lam) end, X, Y)
    if e < bestErr then bestLam, bestErr = lam, e end
  end
  if bestErr < base then return ridgeFit(X, Y, bestLam), true, bestLam, bestErr, base end
  return meanFit(X, Y), false, bestLam, bestErr, base
end

-- 2. Method rounds.
print("\nscouting method (model-guided labelling):")
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local X, YO, YA = {}, {}, {}
  for _, j in ipairs(labList) do
    X[#X+1] = Z[j]; YO[#YO+1] = labO[j]; YA[#YA+1] = labA[j]
  end
  local fo, okO, lamO, eO, bO = bestModel(X, YO)
  local fa, okA, lamA, eA, bA = bestModel(X, YA)
  print(("  round %d: OVR model %s (MAE %.2f vs mean %.2f), Age model %s (MAE %.2f vs mean %.2f)")
        :format(round, okO and ("ridge " .. lamO) or "mean", eO, bO,
                okA and ("ridge " .. lamA) or "mean", eA, bA))
  local wAge = okA and 1 or 0
  local oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
  for _, j in ipairs(labList) do
    oLo, oHi = math.min(oLo, labO[j]), math.max(oHi, labO[j])
    aLo, aHi = math.min(aLo, labA[j]), math.max(aHi, labA[j])
  end
  local cand = {}
  for j = 1, N do
    if labO[j] == nil then
      local no = (fo(Z[j]) - oLo) / (oHi - oLo + 1e-32)
      local na = (fa(Z[j]) - aLo) / (aHi - aLo + 1e-32)
      local s = math.sqrt((math.max(0, 1 - no)^2 + wAge * math.max(0, na)^2)
                          / (1 + wAge))
      cand[#cand+1] = {j = j, s = s}
    end
  end
  if #cand == 0 then break end
  cand = ezr.keysort(cand, function(p) return p.s end)
  local need = math.min(ROUND, BUDGET - oracle.spent())
  local before = oracle.spent()
  for k = 1, math.min(need, #cand) do buy(cand[k].j, "method") end
  print(("           bought %d labels (spent=%d)")
        :format(oracle.spent() - before, oracle.spent()))
  if oracle.spent() == before then break end
end

-- 3/4. True d2h on one shared normalisation.
local oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
for _, j in ipairs(labList) do
  oLo, oHi = math.min(oLo, labO[j]), math.max(oHi, labO[j])
  aLo, aHi = math.min(aLo, labA[j]), math.max(aHi, labA[j])
end
local d2h = {}
for _, j in ipairs(labList) do
  local no = (labO[j] - oLo) / (oHi - oLo + 1e-32)
  local na = (labA[j] - aLo) / (aHi - aLo + 1e-32)
  d2h[j] = math.sqrt(((1 - no)^2 + na^2) / 2)
end

local best = ezr.keysort(labList, function(j) return d2h[j] end)
local picks, pickD, pickO, pickA = {}, {}, {}, {}
print(("\nour method's %d picks (best by true d2h; lower is better):"):format(PICKS))
print(("%4s %6s %5s %5s %6s  %s"):format("rank", "row", "OVR", "Age", "d2h", "found by"))
for k = 1, math.min(PICKS, #best) do
  local j = best[k]
  picks[#picks+1] = j - 1
  pickD[#pickD+1], pickO[#pickO+1], pickA[#pickA+1] = d2h[j], labO[j], labA[j]
  print(("%4d %6d %5s %5s %6.3f  %s"):format(k, j - 1, tostring(labO[j]),
        tostring(labA[j]), d2h[j], source[j]))
end

local randD, randO, randA, methD, methO, methA = {}, {}, {}, {}, {}, {}
for _, j in ipairs(labList) do
  if source[j] == "random" then
    randD[#randD+1], randO[#randO+1], randA[#randA+1] = d2h[j], labO[j], labA[j]
  else
    methD[#methD+1], methO[#methO+1], methA[#methA+1] = d2h[j], labO[j], labA[j]
  end
end

local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0
end
local function median(t)
  local s = ezr.sorted(t)
  local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2
end

local function compare(name, xs, xo, xa)
  local a, b = ezr.sorted(xs), ezr.sorted(randD)
  local real = #a > 1 and #b > 1 and not ezr.same(a, b)
  print(("  %-22s n=%2d  d2h median %.3f mean %.3f | OVR mean %5.1f | Age mean %4.1f")
        :format(name, #xs, median(xs), mean(xs), mean(xo), mean(xa)))
  if #a > 1 and #b > 1 then
    print(("  %-22s vs random: cohen %.2f cliffs %.2f ks %.2f -> %s")
          :format("", ezr.cohen(a, b), ezr.cliffs(a, b), ezr.ks(a, b),
                  real and "a real difference" or "same (noise)"))
  end
  return real
end

print("\nhead to head (true labels):")
compare("random players", randD, randO, randA)
local methReal  = compare("players method looked at", methD, methO, methA)
local picksReal = compare("method's 10 picks", pickD, pickO, pickA)

-- 4c. Resampling: random teams of 10 from the random sample.
local pm, hits = mean(pickD), 0
local team = math.min(PICKS, #randD)
for _ = 1, BOOTS do
  if mean(ezr.some(randD, team)) <= pm then hits = hits + 1 end
end
local p = (hits + 1) / (BOOTS + 1)
print(("\nrandom teams of %d matching our picks' mean d2h: %d of %d (p = %.4f)")
      :format(team, hits, BOOTS, p))

-- 5. Verdict.
local yes = picksReal and median(pickD) < median(randD) and p < 0.05
print(("\nlooked-at players better than random? %s")
      :format((methReal and median(methD) < median(randD)) and "yes" or "not clearly"))
print("Answer: " .. (yes
  and "yes - our method finds clearly better (higher rated, younger) players than random picking."
  or  "no - our method's picks are not clearly better than random picking."))
print(("(labels spent=%d: %d random, %d by the method)")
      :format(oracle.spent(), #randD, #methD))

print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": ['
      .. table.concat(picks, ", ") .. ']}')
