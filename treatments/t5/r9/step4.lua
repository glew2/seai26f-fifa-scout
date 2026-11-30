-- step4.lua : "As new scouting reports come in one at a time, tell me
--              right away if each player is worth a closer look"
-- Plan (at most 50 oracle labels, all spent on scout1000.csv up front):
--   1. Standardise the free columns using scout1000.csv only, since
--      future reports cannot be seen yet. Add two summary features:
--      the mean of each player's best 3 face stats, and his best GK
--      stat.
--   2. Run k-means (k=50) over the 1,000 scout rows. Buy the label of
--      the scout row nearest each centre, so the labels cover the
--      whole space.
--   3. Fit ridge regressions for OVR+ and for Age-. Pick each penalty
--      by leave-one-out MAE. If the Age model does no better than
--      guessing the mean age, Age is dropped from the score.
--   4. Each player gets a predicted distance to heaven (d2h), where
--      high OVR and low Age are best. Scout predictions set the
--      0..1 normalisation.
--   5. Stream the reports in file order. Each report is scored and
--      added to a running pool: all scout scores plus the reports
--      seen so far. The report is flagged right away if its score is
--      in the best TOP fraction of that pool. Later reports are
--      never used.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local K      = 50
local TOP    = 0.10   -- flag the best 10% (by predicted d2h)

ezr.srand(ezr.the.seed)

local function load(p)
  local header, rows = nil, {}
  for row in ezr.csv(p) do
    if not header then header = row else rows[#rows+1] = row end
  end
  return header, rows
end

local header, scout = load(PATH)

-- 1. Feature columns.
local xat, face, gk = {}, {}, {}
local faceNames = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1}
for at, name in ipairs(header) do
  if not name:find"[+-]$" then
    xat[#xat+1] = at
    if faceNames[name] then face[#face+1] = at end
    if name:find"^GK" then gk[#gk+1] = at end
  end
end

-- Fill missing cells with the scout column mean.
local colMean = {}
for _, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(scout) do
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
for j, r in ipairs(scout) do raw[j] = rawFeatures(r) end
local P = #raw[1]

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
local function zed(f)
  local z = {}
  for c = 1, P do z[c] = (f[c] - mu[c]) / sd[c] end
  return z
end
local Z = {}
for j = 1, #raw do Z[j] = zed(raw[j]) end

local function d2(a, b)
  local s = 0
  for c = 1, P do local d = a[c] - b[c]; s = s + d * d end
  return s
end

-- 2. k-means over scout rows; label the row nearest each centre.
local idxs = {}
for j = 1, #Z do idxs[j] = j end
local cent = {}
for _, j in ipairs(ezr.some(idxs, K)) do cent[#cent+1] = ezr.copy(Z[j]) end
local assign = {}
for _ = 1, 10 do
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
    if n > 0 then for c = 1, P do cent[k][c] = s[c] / n end end
  end
end

local chosen, taken = {}, {}
for k = 1, #cent do
  local best, bd = nil, math.huge
  for j = 1, #Z do
    if not taken[j] then
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = j, d end
    end
  end
  if best and #chosen < 50 then taken[best] = true; chosen[#chosen+1] = best end
end

local X, YO, YA = {}, {}, {}
for _, j in ipairs(chosen) do
  local got = oracle.label(j - 1)
  if type(got["OVR+"]) == "number" and type(got["Age-"]) == "number" then
    X[#X+1] = Z[j]; YO[#YO+1] = got["OVR+"]; YA[#YA+1] = got["Age-"]
  end
end
print(("labelled %d scout players (spent=%d)"):format(#X, oracle.spent()))

-- 3. Ridge regression with a leave-one-out choice of penalty.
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

local function loo(fit, Y)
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

local function pick(name, Y)
  local base = loo(meanFit, Y)
  local bestLam, bestErr = nil, math.huge
  for _, lam in ipairs{1, 3, 10, 30, 100, 300, 1000} do
    local e = loo(function(xs, ys) return ridgeFit(xs, ys, lam) end, Y)
    if e < bestErr then bestLam, bestErr = lam, e end
  end
  print(("  %s: ridge lambda=%s LOO MAE=%.3f  (guess-the-mean MAE=%.3f)")
        :format(name, tostring(bestLam), bestErr, base))
  return ridgeFit(X, Y, bestLam), bestErr < base
end

print("\nmodels:")
local ovrModel = pick("OVR+", YO)
local ageModel, ageUseful = pick("Age-", YA)
if not ageUseful then
  print("  Age- is not predictable from the free columns; ranking by OVR only")
end
local wAge = ageUseful and 1 or 0

-- 4. Predicted d2h, normalised by the scout predictions.
local scoutO, scoutA = {}, {}
local oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
for j = 1, #Z do
  scoutO[j], scoutA[j] = ovrModel(Z[j]), ageModel(Z[j])
  oLo, oHi = math.min(oLo, scoutO[j]), math.max(oHi, scoutO[j])
  aLo, aHi = math.min(aLo, scoutA[j]), math.max(aHi, scoutA[j])
end
local function clamp01(v) return math.max(0, math.min(1, v)) end
local function d2h(o, a)
  local no = clamp01((o - oLo) / (oHi - oLo + 1e-32))
  local na = clamp01((a - aLo) / (aHi - aLo + 1e-32))
  return math.sqrt(((1 - no)^2 + wAge * na^2) / (1 + wAge))
end

local pool = {}
for j = 1, #Z do pool[#pool+1] = d2h(scoutO[j], scoutA[j]) end

-- 5. The stream, one report at a time.
local flagged = {}
local n = 0
print(("\nstreaming reports (flag if predicted d2h is in the best %d%% seen so far):")
      :format(math.floor(TOP * 100 + 0.5)))
print(("%6s %7s %6s %6s %7s"):format("report", "OVR~", "Age~", "d2h", "cutoff"))
local hdrSeen = false
for row in ezr.csv(STREAM) do
  if not hdrSeen then hdrSeen = true else
    local id = n; n = n + 1
    local z = zed(rawFeatures(row))
    local o, a = ovrModel(z), ageModel(z)
    local s = d2h(o, a)
    pool[#pool+1] = s
    local srt = ezr.sorted(pool)
    local cut = srt[math.max(1, math.floor(TOP * #srt))]
    if s <= cut then
      flagged[#flagged+1] = id
      print(("%6d %7.2f %6.2f %6.3f %7.3f  <- worth a closer look")
            :format(id, o, a, s, cut))
    end
  end
end
print(("\n%d of %d reports flagged (labels spent=%d)")
      :format(#flagged, n, oracle.spent()))

print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
