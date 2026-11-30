-- step7.lua : "Show me the best trade-offs between how good a player is
--              and how young he is"
-- Goals: OVR+ (higher is better) and Age- (lower is better).
-- Answer: the Pareto front of the labelled players, i.e. those that no
-- other labelled player beats on both goals at once.
-- Plan (at most 50 oracle labels):
--   1. Standardise the free columns of the 1,000 scout rows. Add two
--      summary features: the mean of each player's best 3 face stats,
--      and his best GK stat.
--   2. Run k-means (k=SEED_K) and buy the label of the row nearest each
--      centre, so the first labels cover the whole space.
--   3. Fit ridge regressions for OVR+ and Age-. Pick each penalty by
--      leave-one-out MAE. If Age cannot be predicted better than its
--      mean, use the mean age as the guess.
--   4. Spend the remaining labels in rounds. Each round refits the
--      models, guesses (OVR, Age) for every unlabelled player, sorts
--      the guesses into non-dominated layers, and buys labels from the
--      best layers. When a layer has more players than we can afford,
--      we pick players spread evenly along it.
--   5. The answer is the true Pareto front among all labelled players.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local SEED_K = 25
local ROUND  = 5

ezr.srand(ezr.the.seed)

-- 1. Load and build features.
local header, rows = nil, {}
for row in ezr.csv(PATH) do
  if not header then header = row else rows[#rows+1] = row end
end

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
local N = #rows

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

local function d2(a, b)
  local s = 0
  for c = 1, P do local d = a[c] - b[c]; s = s + d * d end
  return s
end

-- Labels, keyed by 1-based row index.
local labO, labA, labList = {}, {}, {}
local function buy(j)
  if labO[j] ~= nil then return true end
  if oracle.spent() >= BUDGET then return false end
  local got = oracle.label(j - 1)
  if type(got["OVR+"]) == "number" and type(got["Age-"]) == "number" then
    labO[j], labA[j] = got["OVR+"], got["Age-"]
    labList[#labList+1] = j
  else
    labO[j], labA[j] = false, false
  end
  return true
end

-- 2. k-means seeding.
local idxs = {}
for j = 1, N do idxs[j] = j end
local cent = {}
for _, j in ipairs(ezr.some(idxs, SEED_K)) do cent[#cent+1] = ezr.copy(Z[j]) end
local assign = {}
for _ = 1, 10 do
  for j = 1, N do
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
    for j = 1, N do
      if assign[j] == k then
        n = n + 1
        for c = 1, P do s[c] = s[c] + Z[j][c] end
      end
    end
    if n > 0 then for c = 1, P do cent[k][c] = s[c] / n end end
  end
end
local taken = {}
for k = 1, #cent do
  local best, bd = nil, math.huge
  for j = 1, N do
    if not taken[j] then
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = j, d end
    end
  end
  if best then taken[best] = true; buy(best) end
end
print(("seed labels from k-means: %d (spent=%d)"):format(#labList, oracle.spent()))

-- 3. Ridge regression.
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

local function trainingSet(lab)
  local X, YO, YA = {}, {}, {}
  for _, j in ipairs(lab) do
    X[#X+1] = Z[j]; YO[#YO+1] = labO[j]; YA[#YA+1] = labA[j]
  end
  return X, YO, YA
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

-- Choose a penalty once (on the seed labels); nil means "use the mean".
local function pickLambda(name, X, Y)
  local base = loo(meanFit, X, Y)
  local bestLam, bestErr = nil, math.huge
  for _, lam in ipairs{1, 3, 10, 30, 100, 300, 1000} do
    local e = loo(function(xs, ys) return ridgeFit(xs, ys, lam) end, X, Y)
    if e < bestErr then bestLam, bestErr = lam, e end
  end
  print(("  %s: ridge lambda=%s LOO MAE=%.3f (guess-the-mean MAE=%.3f)")
        :format(name, tostring(bestLam), bestErr, base))
  if bestErr < base then return bestLam end
  print(("  %s: not predictable from free columns; using the mean"):format(name))
  return nil
end

local X0, YO0, YA0 = trainingSet(labList)
print("\nmodels (on seed labels):")
local lamO = pickLambda("OVR+", X0, YO0)
local lamA = pickLambda("Age-", X0, YA0)

local function fitWith(lam, X, Y)
  if lam then return ridgeFit(X, Y, lam) end
  return meanFit(X, Y)
end

-- Dominance: higher OVR and lower Age are better.
local function dominates(o1, a1, o2, a2)
  return o1 >= o2 and a1 <= a2 and (o1 > o2 or a1 < a2)
end

-- Non-dominated layers of a list of {j, o, a}.
local function layers(pts)
  local out, left = {}, pts
  while #left > 0 do
    local front, rest = {}, {}
    for _, p in ipairs(left) do
      local dom = false
      for _, q in ipairs(left) do
        if q ~= p and dominates(q.o, q.a, p.o, p.a) then dom = true; break end
      end
      if dom then rest[#rest+1] = p else front[#front+1] = p end
    end
    out[#out+1] = front
    left = rest
  end
  return out
end

-- 4. Rounds of front-directed labelling.
print("\nfront-directed labelling:")
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local X, YO, YA = trainingSet(labList)
  local fo, fa = fitWith(lamO, X, YO), fitWith(lamA, X, YA)
  local pts = {}
  for j = 1, N do
    if labO[j] == nil then pts[#pts+1] = {j = j, o = fo(Z[j]), a = fa(Z[j])} end
  end
  if #pts == 0 then break end
  -- Players we already know dominate some guesses; drop those guesses.
  local cand = {}
  for _, p in ipairs(pts) do
    local dom = false
    for _, j in ipairs(labList) do
      if dominates(labO[j], labA[j], p.o, p.a) then dom = true; break end
    end
    if not dom then cand[#cand+1] = p end
  end
  if #cand == 0 then cand = pts end
  local need = math.min(ROUND, BUDGET - oracle.spent())
  local picks = {}
  for _, layer in ipairs(layers(cand)) do
    if #picks >= need then break end
    local want = need - #picks
    if #layer <= want then
      for _, p in ipairs(layer) do picks[#picks+1] = p end
    else
      local s = ezr.keysort(layer, function(p) return -p.o end)
      local used = {}
      for k = 1, want do
        local at = want == 1 and 1 or
                   1 + math.floor((k - 1) * (#s - 1) / (want - 1) + 0.5)
        while used[at] and at < #s do at = at + 1 end
        if not used[at] then used[at] = true; picks[#picks+1] = s[at] end
      end
    end
  end
  if #picks == 0 then break end
  local before = oracle.spent()
  for _, p in ipairs(picks) do buy(p.j) end
  print(("  round %d: bought %d labels (spent=%d)")
        :format(round, oracle.spent() - before, oracle.spent()))
  if oracle.spent() == before then break end
end

-- 5. True Pareto front among labelled players.
local pts = {}
for _, j in ipairs(labList) do pts[#pts+1] = {j = j, o = labO[j], a = labA[j]} end
local front = layers(pts)[1] or {}
front = ezr.keysort(front, function(p) return -p.o * 1000 + p.a end)

print(("\nBest trade-offs between rating and youth (%d labelled players, spent=%d):")
      :format(#pts, oracle.spent()))
print("no listed player is beaten on both OVR and Age by any other labelled player")
print(("%6s %5s %5s"):format("row", "OVR", "Age"))
local ids = {}
for _, p in ipairs(front) do
  print(("%6d %5s %5s"):format(p.j - 1, tostring(p.o), tostring(p.a)))
  ids[#ids+1] = p.j - 1
end

print('{"front": [' .. table.concat(ids, ", ") .. ']}')
