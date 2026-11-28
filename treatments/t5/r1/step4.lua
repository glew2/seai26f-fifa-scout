-- step4.lua: "As new scouting reports come in one at a time, tell me right
-- away if each player is worth a closer look"
-- Plan (budget: at most 50 labels, all spent BEFORE the stream starts):
--   1. pick 50 pool players by COVERAGE: greedy farthest-point (k-center)
--      in ezr's x-space, so any incoming report has a labelled neighbour;
--   2. buy their OVR+ and Age- labels;
--   3. learn two predictors from the free columns (ridge regression with
--      several penalties, or kNN), each chosen by leave-one-out MAE:
--      one for OVR+ and one for Age-;
--   4. turn the predictions into ezr's distance-to-heaven (d2h, 0 = best:
--      high OVR, young). Use only the pool to fix a threshold: the d2h
--      that the best 15% of the 1,000 pool players reach;
--   5. read stream_reports.csv one row at a time, in file order, and
--      decide on the spot: flag the report if its predicted d2h is at or
--      below the threshold. No decision is ever revisited.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local SPATH  = "../../../data/stream_reports.csv"
local BUDGET = 50
local TOPF   = 0.15          -- flag reports that look like the pool's top 15%

ezr.srand(ezr.the.seed)

-- load pool (goals stay "?")
local tbl = ezr.Tbl(ezr.csv(PATH))
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end

local function clean(r)
  for _, c in ipairs(tbl.cols.x) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end
for _, r in ipairs(tbl.rows) do clean(r) end

--------------------------------------------------------------------------
-- 1. greedy farthest-point selection over the pool
--------------------------------------------------------------------------
local P = #tbl.rows
local near = {}
for k = 1, P do near[k] = math.huge end
local chosen = {}

local cent = {}
for _, c in ipairs(tbl.cols.x) do cent[c.at] = c:mid() end
for _, y in ipairs(tbl.cols.y) do cent[y.at] = "?" end

local function choose(k)
  local r = tbl.rows[k]
  chosen[#chosen+1] = r
  for j = 1, P do
    local d = tbl:distx(tbl.rows[j], r)
    if d < near[j] then near[j] = d end
  end
end

-- seed: the most typical player (nearest the centroid)
local seed, sd = 1, math.huge
for k, r in ipairs(tbl.rows) do
  local d = tbl:distx(cent, r)
  if d < sd then seed, sd = k, d end
end
choose(seed)
while #chosen < BUDGET do
  local far, fd = nil, -1
  for k = 1, P do if near[k] > fd then far, fd = k, near[k] end end
  if fd <= 0 then break end
  choose(far)
end

--------------------------------------------------------------------------
-- 2. buy the labels
--------------------------------------------------------------------------
local ovrY, ageY = {}, {}
local ovrN, ageN = ezr.Num("OVR+"), ezr.Num("Age-")
for k, r in ipairs(chosen) do
  local l = oracle.label(idx[r])
  ovrY[k], ageY[k] = l["OVR+"], l["Age-"]
  ovrN:add(ovrY[k]); ageN:add(ageY[k])
end
print(("labelled %d pool players (spent %d of %d)")
      :format(#chosen, oracle.spent(), BUDGET))
print(("labels: OVR mean %.1f sd %.1f | age mean %.1f sd %.1f")
      :format(ovrN.mu, ovrN:div(), ageN.mu, ageN:div()))

--------------------------------------------------------------------------
-- 3. features + models
--------------------------------------------------------------------------
local SIX = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK  = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}

local function feats(r)
  local v, s = {}, {}
  for k, n in ipairs(SIX) do v[k] = r[at[n]]; s[k] = v[k] end
  table.sort(s, function(a, b) return a > b end)
  local f = {}
  for k = 1, 6 do f[#f+1] = v[k] end
  f[#f+1] = s[1]
  f[#f+1] = (s[1] + s[2] + s[3]) / 3
  f[#f+1] = (v[1]+v[2]+v[3]+v[4]+v[5]+v[6]) / 6
  local g = 0
  for _, n in ipairs(GK) do g = g + r[at[n]] end
  f[#f+1] = g / #GK
  for _, c in ipairs(tbl.cols.x) do f[#f+1] = r[c.at] end
  return f
end

-- standardize with pool statistics
local feat
do
  local n, d, mu, m2 = 0, nil, {}, {}
  for _, r in ipairs(tbl.rows) do
    local f = feats(r)
    d = d or #f
    n = n + 1
    for j = 1, d do
      mu[j] = mu[j] or 0; m2[j] = m2[j] or 0
      local delta = f[j] - mu[j]
      mu[j] = mu[j] + delta / n
      m2[j] = m2[j] + delta * (f[j] - mu[j])
    end
  end
  local s = {}
  for j = 1, d do s[j] = math.sqrt(m2[j] / (n - 1)) + 1e-9 end
  feat = function(r)
    local f = feats(r)
    for j = 1, d do f[j] = (f[j] - mu[j]) / s[j] end
    return f
  end
end

local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p, pv = i, math.abs(A[i][i])
    for k = i + 1, n do
      if math.abs(A[k][i]) > pv then p, pv = k, math.abs(A[k][i]) end
    end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local m = A[k][i] / piv
      if m ~= 0 then
        local Ak, Ai = A[k], A[i]
        for j = i, n do Ak[j] = Ak[j] - m * Ai[j] end
        b[k] = b[k] - m * b[i]
      end
    end
  end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv
  end
  return x
end

local function ridgeFit(X, y, lam, skip)
  local d = #X[1]
  local n, xm, ym = 0, {}, 0
  for j = 1, d do xm[j] = 0 end
  for i = 1, #X do if i ~= skip then
    n = n + 1; ym = ym + y[i]
    for j = 1, d do xm[j] = xm[j] + X[i][j] end
  end end
  ym = ym / n
  for j = 1, d do xm[j] = xm[j] / n end
  local A, b = {}, {}
  for j = 1, d do
    A[j] = {}
    for k = 1, d do A[j][k] = 0 end
    A[j][j] = lam; b[j] = 0
  end
  for i = 1, #X do if i ~= skip then
    local c = {}
    for j = 1, d do c[j] = X[i][j] - xm[j] end
    local yc = y[i] - ym
    for j = 1, d do
      local cj, Aj = c[j], A[j]
      b[j] = b[j] + cj * yc
      for k = j, d do Aj[k] = Aj[k] + cj * c[k] end
    end
  end end
  for j = 1, d do for k = 1, j - 1 do A[j][k] = A[k][j] end end
  local w = solve(A, b)
  local b0 = ym
  for j = 1, d do b0 = b0 - w[j] * xm[j] end
  return function(f)
    local s = b0
    for j = 1, d do s = s + w[j] * f[j] end
    return s
  end
end

local function knn(r, ys, k, skip)
  local t = {}
  for i, c in ipairs(chosen) do
    if i ~= skip then t[#t+1] = {tbl:distx(r, c), ys[i]} end
  end
  table.sort(t, function(a, b) return a[1] < b[1] end)
  local s, w = 0, 0
  for j = 1, math.min(k, #t) do
    local wt = 1 / (t[j][1] + 1e-6)
    s, w = s + wt * t[j][2], w + wt
  end
  return s / w
end

local X = {}
for i, r in ipairs(chosen) do X[i] = feat(r) end
local n = #chosen

-- pick a model for one goal by leave-one-out MAE
local function build(goal, ys)
  local cands = {}
  for _, lam in ipairs({1, 3, 10, 30, 100, 300}) do
    local err = 0
    for i = 1, n do err = err + math.abs(ridgeFit(X, ys, lam, i)(X[i]) - ys[i]) end
    cands[#cands+1] = {mae = err / n, name = ("ridge lam=%s"):format(ezr.show(lam)),
      make = function()
        local f = ridgeFit(X, ys, lam, nil)
        return function(r) return f(feat(r)) end end}
  end
  for _, k in ipairs({1, 3, 5, 8}) do
    local err = 0
    for i = 1, n do err = err + math.abs(knn(chosen[i], ys, k, i) - ys[i]) end
    cands[#cands+1] = {mae = err / n, name = ("knn k=%d"):format(k),
      make = function() return function(r) return knn(r, ys, k, nil) end end}
  end
  local mean = ezr.adds(ys).mu
  local err = 0
  for i = 1, n do err = err + math.abs(ys[i] - mean) end
  print(("\n%s: leave-one-out MAE (baseline: always-the-mean %.2f)"):format(goal, err / n))
  table.sort(cands, function(a, b) return a.mae < b.mae end)
  for k = 1, math.min(4, #cands) do
    print(("  %-16s %6.2f"):format(cands[k].name, cands[k].mae))
  end
  print(("  chosen: %s"):format(cands[1].name))
  local lo, hi = math.huge, -math.huge
  for _, y in ipairs(ys) do lo, hi = math.min(lo, y), math.max(hi, y) end
  local f = cands[1].make()
  return function(r) return math.max(lo - 3, math.min(hi + 3, f(r))) end
end

local predOVR = build("OVR+", ovrY)
local predAge = build("Age-", ageY)

--------------------------------------------------------------------------
-- 4. predicted distance to heaven, and a threshold from the pool alone
--------------------------------------------------------------------------
local function d2h(o, a)
  local p = ezr.the.p
  local d1 = math.abs(ovrN:norm(o) - ovrN.heaven)
  local d2 = math.abs(ageN:norm(a) - ageN.heaven)
  return ((d1 ^ p + d2 ^ p) / 2) ^ (1 / p)
end

local poolD = {}
for k, r in ipairs(tbl.rows) do poolD[k] = d2h(predOVR(r), predAge(r)) end
table.sort(poolD)
local cut = poolD[math.max(1, math.floor(TOPF * #poolD))]
print(("\nthreshold: predicted d2h <= %.3f (best %d%% of the pool)")
      :format(cut, math.floor(TOPF * 100 + 0.5)))

--------------------------------------------------------------------------
-- 5. the stream: one report at a time, decide immediately
--------------------------------------------------------------------------
print("\nstream decisions (flagged reports only):")
print(("%5s %7s %7s %7s"):format("row", "predOVR", "predAge", "d2h"))
local flagged, header, k, seen = {}, nil, -1, 0
for srow in ezr.csv(SPATH) do
  if not header then
    header = srow
  else
    k = k + 1
    seen = seen + 1
    local r = {}
    for j, name in ipairs(header) do
      if at[name] then r[at[name]] = srow[j] end
    end
    clean(r)
    local o, a = predOVR(r), predAge(r)
    local d = d2h(o, a)
    if d <= cut then
      flagged[#flagged+1] = k
      print(("%5d %7.1f %7.1f %7.3f  -> LOOK"):format(k, o, a, d))
    end
  end
end
print(("\nreports seen %d, flagged %d (%.0f%%); labels spent %d of %d")
      :format(seen, #flagged, 100 * #flagged / math.max(1, seen),
              oracle.spent(), BUDGET))

local out = {}
for _, f in ipairs(flagged) do out[#out+1] = tostring(f) end
print('{"flagged": [' .. table.concat(out, ", ") .. ']}')
