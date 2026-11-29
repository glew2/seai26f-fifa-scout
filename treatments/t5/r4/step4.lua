-- step4.lua: "As new scouting reports come in one at a time, tell me
-- right away if each player is worth a closer look"
-- Plan:
--  1. From scout1000.csv (free columns only), pick 50 players that
--     spread over the stats space (farthest-point sampling on z-scored
--     columns), and buy their OVR+ and Age- labels.
--  2. Fit ridge regressions for OVR and Age on those 50. Lambda is
--     chosen by leave-one-out error.
--  3. Score each player by predicted distance to heaven (d2h). Heaven
--     is high OVR and low Age, with both goals normalized over the
--     labelled range. A lower d2h is better.
--  4. Reference pool = predicted d2h of all 1000 scout players.
--     Stream the reports one at a time. Add each report's score to the
--     pool. Flag the report if its score is in the best 20% of the pool
--     so far. Each decision uses only past and present information.
local ezr    = require"ezr"
local oracle = require"oracle"

local TRAIN  = "../../../data/scout1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local BUDGET = 50
local TOPF   = 0.20

ezr.srand(ezr.the.seed)

-- load scout1000 ------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(TRAIN) do
  if not header then header = r else rows[#rows+1] = r end end
local xat = {}
for j, name in ipairs(header) do
  if not tostring(name):find"[+-]$" then xat[#xat+1] = j end end
local D = #xat
print(("loaded %d scout players, %d free columns"):format(#rows, D))

-- column stats for missing cells and z-scores
local mu, sd = {}, {}
for d, j in ipairs(xat) do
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

local function feat(r)
  local v = {}
  for d, j in ipairs(xat) do
    local x = type(r[j]) == "number" and r[j] or mu[d]
    v[d] = (x - mu[d]) / sd[d] end
  return v end

local F = {}
for i, r in ipairs(rows) do F[i] = feat(r) end

local function d2(a, b)
  local s = 0
  for d = 1, D do local e = a[d] - b[d]; s = s + e * e end
  return s end

-- 1. choose whom to label: farthest-point sampling ----------------------
local chosen, taken, near = {}, {}, {}
do
  -- start from the player nearest the centre (all zeros after z-scoring)
  local zero = {}; for d = 1, D do zero[d] = 0 end
  local bi, bd = 1, math.huge
  for i, v in ipairs(F) do
    local dd = d2(v, zero); if dd < bd then bi, bd = i, dd end end
  chosen[1], taken[bi] = bi, true
  for i, v in ipairs(F) do near[i] = d2(v, F[bi]) end
  while #chosen < BUDGET do
    local pi, pd = nil, -1
    for i = 1, #F do
      if not taken[i] and near[i] > pd then pi, pd = i, near[i] end end
    chosen[#chosen+1], taken[pi] = pi, true
    for i, v in ipairs(F) do near[i] = math.min(near[i], d2(v, F[pi])) end
  end end

local LX, LO, LA = {}, {}, {}
for _, i in ipairs(chosen) do
  local g = oracle.label(i - 1)
  if type(g["OVR+"]) == "number" and type(g["Age-"]) == "number" then
    LX[#LX+1], LO[#LO+1], LA[#LA+1] = F[i], g["OVR+"], g["Age-"] end end
assert(oracle.spent() <= BUDGET, "over budget")
print(("labels spent: %d"):format(oracle.spent()))
local os_, as_ = ezr.adds(LO), ezr.adds(LA)
print(("labelled: OVR mean %.1f sd %.1f | Age mean %.1f sd %.1f")
  :format(os_.mu, os_:div(), as_.mu, as_:div()))

-- 2. ridge regression ---------------------------------------------------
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
        for k = c, n do A[r][k] = A[r][k] - f * A[c][k] end
        b[r] = b[r] - f * b[c] end end end
  local w = {}
  for c = n, 1, -1 do
    local s = b[c]
    for k = c + 1, n do s = s - A[c][k] * w[k] end
    w[c] = s / A[c][c] end
  return w end

local function ridge(X, Y, lam)
  local n = D + 1
  local A, b = {}, {}
  for r = 1, n do
    A[r] = {}; b[r] = 0
    for c = 1, n do A[r][c] = 0 end end
  for i, v in ipairs(X) do
    local x = {1}
    for d = 1, D do x[d+1] = v[d] end
    for r = 1, n do
      local xr = x[r]
      b[r] = b[r] + xr * Y[i]
      local Ar = A[r]
      for c = 1, n do Ar[c] = Ar[c] + xr * x[c] end end end
  for r = 2, n do A[r][r] = A[r][r] + lam end
  A[1][1] = A[1][1] + 1e-6
  local w = solve(A, b, n)
  return function(v)
    local s = w[1]
    for d = 1, D do s = s + w[d+1] * v[d] end
    return s end end

local function fit(Y, name)
  local best
  for _, lam in ipairs{1, 3, 10, 30, 100, 300} do
    local err = 0
    for i = 1, #LX do
      local X, YY = {}, {}
      for j = 1, #LX do
        if j ~= i then X[#X+1] = LX[j]; YY[#YY+1] = Y[j] end end
      err = err + math.abs(ridge(X, YY, lam)(LX[i]) - Y[i]) end
    err = err / #LX
    if not best or err < best.err then best = {lam = lam, err = err} end end
  local lo, hi = math.huge, -math.huge
  for _, y in ipairs(Y) do lo, hi = math.min(lo, y), math.max(hi, y) end
  print(("%s model: ridge lambda=%s, leave-one-out MAE %.2f")
    :format(name, best.lam, best.err))
  local f = ridge(LX, Y, best.lam)
  return function(v) return math.max(lo - 3, math.min(hi + 3, f(v))) end,
         lo, hi end

local predO, oLo, oHi = fit(LO, "OVR")
local predA, aLo, aHi = fit(LA, "Age")

-- 3. goodness = predicted distance to heaven ----------------------------
local function d2h(o, a)
  local no = (o - oLo) / (oHi - oLo + 1e-32)
  local na = (a - aLo) / (aHi - aLo + 1e-32)
  no, na = math.max(0, math.min(1, no)), math.max(0, math.min(1, na))
  return math.sqrt(((1 - no)^2 + na^2) / 2) end

local pool = {}
for _, v in ipairs(F) do pool[#pool+1] = d2h(predO(v), predA(v)) end

-- insert into the sorted pool, then find the cut for the top TOPF
table.sort(pool)
local function insert(x)
  local lo, hi = 1, #pool + 1
  while lo < hi do
    local m = math.floor((lo + hi) / 2)
    if pool[m] < x then lo = m + 1 else hi = m end end
  table.insert(pool, lo, x) end
local function cut() return pool[math.max(1, math.floor(TOPF * #pool))] end
print(("initial flag threshold (best %d%% of scout pool): d2h <= %.3f")
  :format(TOPF * 100, cut()))

-- 4. the stream -----------------------------------------------------------
print("\nstreaming reports (flagged ones shown):")
print(("  %5s %6s %6s %6s %6s"):format("row", "OVR~", "Age~", "d2h~", "cut"))
local flagged, n, sheader = {}, 0, nil
for r in ezr.csv(STREAM) do
  if not sheader then sheader = r
  else
    local row = n; n = n + 1
    local v = feat(r)
    local o, a = predO(v), predA(v)
    local s = d2h(o, a)
    insert(s)
    local c = cut()
    if s <= c then
      flagged[#flagged+1] = row
      print(("  %5d %6.1f %6.1f %6.3f %6.3f  <- worth a closer look")
        :format(row, o, a, s, c)) end end end

print(("\nread %d reports, flagged %d (%.0f%%)")
  :format(n, #flagged, 100 * #flagged / math.max(1, n)))
local out = {}
for _, f in ipairs(flagged) do out[#out+1] = tostring(f) end
print('{"flagged": [' .. table.concat(out, ", ") .. ']}')
