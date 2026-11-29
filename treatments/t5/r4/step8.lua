-- step8.lua: "Which one stat should this youngster work on to raise
-- his rating the most?"
-- Plan (at most 50 labels):
--  1. Label the 10 youngsters themselves. Then label their nearest
--     neighbours in the free-stats space, taking one neighbour per
--     youngster in turn, until 50 labels are spent. A model of
--     OVR "around" each youngster needs players who play like him.
--  2. Pick one ridge penalty for all models by leave-one-out error
--     over all labelled players.
--  3. For each youngster, fit a LOCAL linear model of OVR. Each
--     labelled player is weighted by exp(-d^2/h), where d is his
--     distance to the youngster and h is the median d^2. The slope
--     of a stat estimates how many OVR points one more point of that
--     stat is worth for a player of this type.
--  4. Trainable stats are the detailed attributes. The six headline
--     aggregates, weak foot, skill moves and the goals are left out.
--     Goalkeeping stats count only for goalkeepers. The gain of a
--     stat = slope * room to grow (up to +5 points, capped at 99).
--     The advice is the stat with the largest gain.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local YOUNG  = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local STEP   = 5

ezr.srand(ezr.the.seed)

-- load -------------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(PATH) do
  if not header then header = r else rows[#rows+1] = r end end
local at = {}
for j, name in ipairs(header) do at[name] = j end
print(("loaded %d players"):format(#rows))

local SKIP = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1,
              ["Weak foot"]=1, ["Skill moves"]=1}
local cand, isGKcol = {}, {}
for j, name in ipairs(header) do
  name = tostring(name)
  if not name:find"[+-]$" and not SKIP[name] then
    cand[#cand+1] = j
    if name:find"^GK " then isGKcol[j] = true end end end
local D = #cand
print(("trainable stats: %d"):format(D))

-- z-scores ------------------------------------------------------------------
local mu, sd = {}, {}
for d, j in ipairs(cand) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[j]) == "number" then s, n = s + r[j], n + 1 end end
  mu[d] = n > 0 and s / n or 0
  local q = 0
  for _, r in ipairs(rows) do
    local v = type(r[j]) == "number" and r[j] or mu[d]
    q = q + (v - mu[d])^2 end
  sd[d] = math.sqrt(q / math.max(1, #rows - 1))
  if sd[d] < 1e-9 then sd[d] = 1 end end

local function raw(r, d)
  local j = cand[d]
  return type(r[j]) == "number" and r[j] or mu[d] end

local F = {}
for i, r in ipairs(rows) do
  local v = {}
  for d = 1, D do v[d] = (raw(r, d) - mu[d]) / sd[d] end
  F[i] = v end

local function d2(a, b)
  local s = 0
  for d = 1, D do local e = a[d] - b[d]; s = s + e * e end
  return s end

-- 1. labels --------------------------------------------------------------------
local labelled, LI, LO, LA = {}, {}, {}, {}
local function buy(i)
  if labelled[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)
  labelled[i] = true
  if type(g["OVR+"]) == "number" then
    LI[#LI+1], LO[#LO+1], LA[#LA+1] = i, g["OVR+"], g["Age-"] end end

local ages, ovrs = {}, {}
for _, y in ipairs(YOUNG) do
  buy(y + 1)
  local g = oracle.label(y)   -- free: already bought
  ovrs[y], ages[y] = g["OVR+"], g["Age-"] end

local near = {}
for k, y in ipairs(YOUNG) do
  local t = {}
  for i = 1, #rows do
    if i ~= y + 1 then t[#t+1] = {i, d2(F[i], F[y+1])} end end
  table.sort(t, function(a, b) return a[2] < b[2] end)
  near[k] = t end
local ptr = {}
for k = 1, #YOUNG do ptr[k] = 1 end
local moved = true
while oracle.spent() < BUDGET and moved do
  moved = false
  for k = 1, #YOUNG do
    local t = near[k]
    while ptr[k] <= #t and labelled[t[ptr[k]][1]] do ptr[k] = ptr[k] + 1 end
    if ptr[k] <= #t and oracle.spent() < BUDGET then
      buy(t[ptr[k]][1]); moved = true end end end
assert(oracle.spent() <= BUDGET, "over budget")
print(("labels spent: %d (%d youngsters + neighbours)")
  :format(oracle.spent(), #YOUNG))

-- 2. weighted ridge --------------------------------------------------------------
local function solve(A, b, n)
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
        local Ar, Ac = A[r], A[c]
        for k = c, n do Ar[k] = Ar[k] - f * Ac[k] end
        b[r] = b[r] - f * b[c] end end end
  local w = {}
  for c = n, 1, -1 do
    local s = b[c]
    for k = c + 1, n do s = s - A[c][k] * w[k] end
    w[c] = s / A[c][c] end
  return w end

-- X: list of feature vectors, Y: targets, W: weights (nil = all 1)
local function ridge(X, Y, W, lam)
  local n = D + 1
  local A, b = {}, {}
  for r = 1, n do
    A[r] = {}; b[r] = 0
    for c = 1, n do A[r][c] = 0 end end
  for i, v in ipairs(X) do
    local w = W and W[i] or 1
    local x = {1}
    for d = 1, D do x[d+1] = v[d] end
    for r = 1, n do
      local xr, Ar = x[r] * w, A[r]
      b[r] = b[r] + xr * Y[i]
      for c = 1, n do Ar[c] = Ar[c] + xr * x[c] end end end
  for r = 2, n do A[r][r] = A[r][r] + lam end
  A[1][1] = A[1][1] + 1e-6
  return solve(A, b, n) end

local function predict(w, v)
  local s = w[1]
  for d = 1, D do s = s + w[d+1] * v[d] end
  return s end

local LX = {}
for k, i in ipairs(LI) do LX[k] = F[i] end

local bestLam
do
  local best
  for _, lam in ipairs{1, 3, 10, 30, 100} do
    local err = 0
    for i = 1, #LX do
      local X, Y = {}, {}
      for j = 1, #LX do
        if j ~= i then X[#X+1] = LX[j]; Y[#Y+1] = LO[j] end end
      err = err + math.abs(predict(ridge(X, Y, nil, lam), LX[i]) - LO[i]) end
    err = err / #LX
    print(("  ridge lambda=%-4s leave-one-out OVR MAE %.2f"):format(lam, err))
    if not best or err < best then best, bestLam = err, lam end end
  print(("chosen lambda: %s"):format(bestLam)) end

-- 3+4. advice per youngster --------------------------------------------------------
local advice = {}
print("\nadvice per youngster (gain = predicted OVR points from up to +5 in that stat):")
for _, y in ipairs(YOUNG) do
  local i = y + 1
  local r, v = rows[i], F[i]
  -- goalkeeper?
  local gs, gn, os_, on = 0, 0, 0, 0
  for d = 1, D do
    if isGKcol[cand[d]] then gs, gn = gs + raw(r, d), gn + 1
    else os_, on = os_ + raw(r, d), on + 1 end end
  local gk = gn > 0 and on > 0 and gs / gn > os_ / on
  -- local weights
  local dd = {}
  for k = 1, #LX do dd[k] = d2(LX[k], v) end
  local sdd = ezr.sorted(dd)
  local h = sdd[math.floor(#sdd / 2) + 1] + 1e-9
  local W = {}
  for k = 1, #LX do W[k] = math.exp(-dd[k] / h) + 0.01 end
  local w = ridge(LX, LO, W, bestLam)

  local gains = {}
  for d = 1, D do
    local j = cand[d]
    if gk or not isGKcol[j] then
      local x = raw(r, d)
      local room = math.max(0, math.min(STEP, 99 - x))
      gains[#gains+1] = {name = tostring(header[j]), x = x,
                         g = w[d+1] / sd[d] * room} end end
  gains = ezr.keysort(gains, function(t) return -t.g end)
  advice[y] = gains[1].name
  print(("  row %4d (OVR %s, Age %s%s):"):format(
    y, tostring(ovrs[y]), tostring(ages[y]), gk and ", goalkeeper" or ""))
  for k = 1, math.min(3, #gains) do
    local t = gains[k]
    print(("      %d. %-20s now %3d  gain %+5.2f"):format(k, t.name, t.x, t.g)) end end

local out = {}
for _, y in ipairs(YOUNG) do
  local nm = advice[y]:gsub('\\', '\\\\'):gsub('"', '\\"')
  out[#out+1] = ('"%d": "%s"'):format(y, nm) end
print('{"advice": {' .. table.concat(out, ", ") .. '}}')
