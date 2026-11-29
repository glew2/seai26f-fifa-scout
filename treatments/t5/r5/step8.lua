-- step8.lua : "Which one stat should this youngster work on to raise his
-- rating the most?"
-- Plan:
--   1. Free columns only. The model is built on the detailed in-game
--      attributes (Acceleration ... Aggression, GK skills). The face stats
--      PAC..PHY are left out because they are just summaries of those.
--   2. Spend the 50 labels where the question lives:
--        - the 10 youngsters themselves (their true OVR+),
--        - their 2 nearest look-alikes each (players of the same type),
--        - the rest on diverse players (k-means++), for global shape.
--   3. For each youngster, fit a LOCALLY weighted ridge regression of OVR+
--      on the standardized attributes. Labelled players that resemble him
--      count more, because rating formulas differ by position. Lambda is
--      tuned by leave-one-out.
--   4. "Work on" = the trainable stat whose realistic +5 improvement
--      (capped at 99) gives the biggest predicted OVR+ gain. Goalkeepers
--      (GK skills far above outfield skills) choose from GK skills and
--      Reactions; everyone else chooses from the outfield attributes.
--   5. A bootstrap over the labelled players shows how stable each pick is.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local YOUNG  = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}  -- 0-based
local NEAR   = 2      -- look-alikes labelled per youngster
local STEP   = 5      -- training improvement considered, in stat points
local BOOTS  = 100

ezr.srand(ezr.the.seed)

-- 1. load --------------------------------------------------------------------
local names, pool = nil, {}
for r in ezr.csv(FILE) do
  if not names then names = r else pool[#pool+1] = r end end
local N = #pool

local function colAt(nm)
  for j, s in ipairs(names) do if s == nm then return j end end
  return nil end

local OUTF = {"Acceleration","Sprint Speed","Positioning","Finishing",
  "Shot Power","Long Shots","Volleys","Penalties","Vision","Crossing",
  "Free Kick Accuracy","Short Passing","Long Passing","Curve","Dribbling",
  "Agility","Balance","Reactions","Ball Control","Composure","Interceptions",
  "Heading Accuracy","Def Awareness","Standing Tackle","Sliding Tackle",
  "Jumping","Stamina","Strength","Aggression"}
local GKS  = {"GK Diving","GK Handling","GK Kicking","GK Positioning",
  "GK Reflexes"}

local XN, XJ, isGKcol = {}, {}, {}
for _, nm in ipairs(OUTF) do
  local j = colAt(nm)
  if j then XN[#XN+1], XJ[#XJ+1] = nm, j end end
local nOut = #XN
for _, nm in ipairs(GKS) do
  local j = colAt(nm)
  if j then XN[#XN+1], XJ[#XJ+1] = nm, j; isGKcol[#XN] = true end end
local D = #XN

local mean = {}
for d = 1, D do
  local s, n = 0, 0
  for _, r in ipairs(pool) do
    local v = r[XJ[d]]
    if type(v) == "number" then s, n = s + v, n + 1 end end
  mean[d] = n > 0 and s / n or 0 end
local V = {}
for i, r in ipairs(pool) do
  local x = {}
  for d = 1, D do
    local v = r[XJ[d]]
    x[d] = type(v) == "number" and v or mean[d] end
  V[i] = x end
local sdv = {}
for d = 1, D do
  local v = 0
  for i = 1, N do v = v + (V[i][d] - mean[d])^2 end
  sdv[d] = math.sqrt(v / (N - 1)) + 1e-9 end
local Z = {}
for i = 1, N do
  local z = {}
  for d = 1, D do z[d] = (V[i][d] - mean[d]) / sdv[d] end
  Z[i] = z end

local function dist2(a, b)
  local s = 0
  for d = 1, D do s = s + (a[d] - b[d])^2 end
  return s end

local function isKeeper(i)
  local g, ng, o, no = 0, 0, 0, 0
  for d = 1, D do
    if isGKcol[d] then g, ng = g + V[i][d], ng + 1
    else o, no = o + V[i][d], no + 1 end end
  if ng == 0 then return false end
  return g / ng > o / math.max(1, no) + 10 end

print(("loaded %d players; model uses %d detailed attributes"):format(N, D))

-- 2. labelling -----------------------------------------------------------------
local LI, LO, LA, isLab, TO, TA = {}, {}, {}, {}, {}, {}
local function buy(i)
  if isLab[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)            -- oracle rows are 0-based
  isLab[i] = true
  if type(g["OVR+"]) == "number" then
    TO[i], TA[i] = g["OVR+"], g["Age-"]
    LI[#LI+1], LO[#LO+1] = i, g["OVR+"] end end

for _, y in ipairs(YOUNG) do buy(y + 1) end
for _, y in ipairs(YOUNG) do
  local i, c = y + 1, {}
  for j = 1, N do if j ~= i then c[#c+1] = {j, dist2(Z[i], Z[j])} end end
  table.sort(c, function(a, b)
    if a[2] == b[2] then return a[1] < b[1] end
    return a[2] < b[2] end)
  local got = 0
  for _, p in ipairs(c) do
    if got >= NEAR then break end
    if not isLab[p[1]] then buy(p[1]); got = got + 1 end end end
print(("youngsters + look-alikes: %d labels"):format(oracle.spent()))

-- diverse fill (k-means++ seeded from what we already hold)
local near = {}
for i = 1, N do
  local m = math.huge
  for _, j in ipairs(LI) do m = math.min(m, dist2(Z[i], Z[j])) end
  near[i] = m end
while oracle.spent() < BUDGET do
  local tot = 0
  for i = 1, N do if not isLab[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, N do
    if not isLab[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = N, 1, -1 do if not isLab[i] then pick = i; break end end end
  if not pick then break end
  buy(pick)
  for i = 1, N do
    local dd = dist2(Z[i], Z[pick])
    if dd < near[i] then near[i] = dd end end end
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

-- 3. weighted ridge --------------------------------------------------------------
local function solve(A, b)
  local n = #b
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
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

-- ids: list of pool indices; W: weights (same order) or nil
local function wridge(ids, W, lam)
  local n, sw, my, mx = #ids, 0, 0, {}
  for d = 1, D do mx[d] = 0 end
  for k = 1, n do
    local w = W and W[k] or 1
    sw, my = sw + w, my + w * TO[ids[k]]
    for d = 1, D do mx[d] = mx[d] + w * Z[ids[k]][d] end end
  my = my / sw
  for d = 1, D do mx[d] = mx[d] / sw end
  local C = {}
  for k = 1, n do
    local c = {}
    for d = 1, D do c[d] = Z[ids[k]][d] - mx[d] end
    C[k] = c end
  local A, b = {}, {}
  for p = 1, D do A[p], b[p] = {}, 0 end
  for p = 1, D do
    for q = p, D do
      local s = 0
      for k = 1, n do s = s + (W and W[k] or 1) * C[k][p] * C[k][q] end
      A[p][q], A[q][p] = s, s end
    A[p][p] = A[p][p] + lam
    for k = 1, n do
      b[p] = b[p] + (W and W[k] or 1) * C[k][p] * (TO[ids[k]] - my) end end
  local w = solve(A, b)
  return w, function(x)
    local s = my
    for d = 1, D do s = s + w[d] * (x[d] - mx[d]) end
    return s end end

local LAM, bestErr = 10, math.huge
for _, lam in ipairs{1, 3, 10, 30, 100} do
  local err = 0
  for i = 1, #LI do
    local ids = {}
    for j = 1, #LI do if j ~= i then ids[#ids+1] = LI[j] end end
    local _, f = wridge(ids, nil, lam)
    err = err + math.abs(f(Z[LI[i]]) - TO[LI[i]]) end
  err = err / #LI
  if err < bestErr then LAM, bestErr = lam, err end end
print(("ridge lambda=%s  (LOO MAE of OVR+ = %.2f)"):format(tostring(LAM), bestErr))

local function weightsFor(i, ids)
  local ds = {}
  for k, j in ipairs(ids) do ds[k] = math.sqrt(dist2(Z[i], Z[j])) end
  local s = ezr.sorted(ds)
  local h = s[math.floor(#s / 2) + 1] + 1e-9
  local W = {}
  for k = 1, #ids do W[k] = math.exp(-0.5 * (ds[k] / h)^2) + 0.02 end
  return W end

local function candidates(i)
  local c, gk = {}, isKeeper(i)
  for d = 1, D do
    if gk then
      if isGKcol[d] or XN[d] == "Reactions" then c[#c+1] = d end
    elseif not isGKcol[d] then c[#c+1] = d end end
  return c, gk end

local function gains(i, w)
  local out = {}
  local cand = candidates(i)
  for _, d in ipairs(cand) do
    local step = math.max(0, math.min(STEP, 99 - V[i][d]))
    out[#out+1] = {d = d, gain = w[d] / sdv[d] * step} end
  table.sort(out, function(a, b)
    if a.gain == b.gain then return a.d < b.d end
    return a.gain > b.gain end)
  return out end

-- 4. advice --------------------------------------------------------------------
local advice = {}
print(("\nfor each youngster: predicted OVR+ gain from +%d points in a stat"):format(STEP))
print(("%5s %4s %4s %4s  %-20s %6s  %-18s %6s  %-18s %6s  %5s"):format(
  "row","OVR","Age","pos","best stat","gain","2nd","gain","3rd","gain","boot"))
for _, y in ipairs(YOUNG) do
  local i = y + 1
  local W = weightsFor(i, LI)
  local w = wridge(LI, W, LAM)
  local g = gains(i, w)
  local pick = g[1].d
  -- bootstrap stability
  local agree = 0
  for _ = 1, BOOTS do
    local ids, ww = {}, {}
    for _ = 1, #LI do
      local k = ezr.rand(#LI)
      ids[#ids+1], ww[#ww+1] = LI[k], W[k] end
    local wb = wridge(ids, ww, LAM)
    if gains(i, wb)[1].d == pick then agree = agree + 1 end end
  local _, gk = candidates(i)
  local function nm(k) return g[k] and XN[g[k].d] or "-" end
  local function gv(k) return g[k] and g[k].gain or 0 end
  print(("%5d %4s %4s %4s  %-20s %+6.2f  %-18s %+6.2f  %-18s %+6.2f  %4d%%"):format(
    y, tostring(TO[i] or "?"), tostring(TA[i] or "?"), gk and "GK" or "out",
    nm(1), gv(1), nm(2), gv(2), nm(3), gv(3), math.floor(100 * agree / BOOTS)))
  advice[#advice+1] = {y, XN[pick]} end

print("\n(gain = predicted OVR+ rise; boot = % of bootstrap refits that agree)")
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

local parts = {}
for _, a in ipairs(advice) do
  parts[#parts+1] = ('"%d": "%s"'):format(a[1], a[2]) end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
