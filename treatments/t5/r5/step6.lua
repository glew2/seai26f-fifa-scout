-- step6.lua : "Give me a simple rule of thumb for spotting a future star"
-- A future star = high OVR+ and low Age- (young), i.e. a small distance to
-- heaven (d2h). The rule must be hand-usable: at most 3 conditions, all
-- must hold, each "free column <= or >= number".
-- Plan:
--   1. Spend the 50 labels well: 30 diverse players (k-means++ seeding over
--      standardized free columns), then 20 players that a first ridge model
--      predicts to be stars, which sharpens the good end.
--   2. Fit ridge models (lambda by leave-one-out) for OVR+ and Age-, then
--      score all 1,000 players. Labelled players keep their true goals.
--   3. "Star" = best 15% of the pool by d2h.
--   4. Beam search over conditions "col >= q" / "col <= q" (q = rounded
--      deciles) for the conjunction of <= 3 conditions with the best F1.
--      Drop any condition that does not help.
--   5. Check the rule against the 50 true labels only.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local BUDGET  = 50
local DIVERSE = 30
local STARF   = 0.15  -- top fraction of the pool called "stars"
local BEAM    = 8
local MINCOV  = 15    -- a rule must cover at least this many pool players

ezr.srand(ezr.the.seed)

-- 1. load ------------------------------------------------------------------
local names, pool = nil, {}
for r in ezr.csv(FILE) do
  if not names then names = r else pool[#pool+1] = r end end
local N = #pool

local XN, XJ = {}, {}
for j, s in ipairs(names) do
  if not s:find"[+-]$" then XN[#XN+1], XJ[#XJ+1] = s, j end end
local D = #XN

local mean = {}
for d = 1, D do
  local s, n = 0, 0
  for _, r in ipairs(pool) do
    local v = r[XJ[d]]
    if type(v) == "number" then s, n = s + v, n + 1 end end
  mean[d] = n > 0 and s / n or 0 end

local V = {}   -- imputed raw values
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

print(("loaded %d players, %d free columns"):format(N, D))

-- 2. ridge ------------------------------------------------------------------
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

local function ridgeFit(X, Y, lam)
  local n = #X
  local my = 0; for _, y in ipairs(Y) do my = my + y end; my = my / n
  local mx = {}
  for d = 1, D do
    local s = 0; for _, x in ipairs(X) do s = s + x[d] end; mx[d] = s / n end
  local C = {}
  for k = 1, n do
    local c = {}
    for d = 1, D do c[d] = X[k][d] - mx[d] end
    C[k] = c end
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0 end
  for p = 1, D do
    for q = p, D do
      local s = 0
      for k = 1, n do s = s + C[k][p] * C[k][q] end
      A[p][q], A[q][p] = s, s end
    A[p][p] = A[p][p] + lam
    for k = 1, n do b[p] = b[p] + C[k][p] * (Y[k] - my) end end
  local w = solve(A, b)
  return function(x)
    local s = my
    for d = 1, D do s = s + w[d] * (x[d] - mx[d]) end
    return s end end

local function tuned(X, Y, label)
  local best, bestErr = 10, math.huge
  for _, lam in ipairs{1, 10, 30, 100} do
    local err = 0
    for i = 1, #X do
      local XX, YY = {}, {}
      for j = 1, #X do if j ~= i then XX[#XX+1], YY[#YY+1] = X[j], Y[j] end end
      err = err + math.abs(ridgeFit(XX, YY, lam)(X[i]) - Y[i]) end
    err = err / #X
    if err < bestErr then best, bestErr = lam, err end end
  print(("  %-5s ridge lambda=%-4s LOO MAE=%.2f"):format(
    label, tostring(best), bestErr))
  return ridgeFit(X, Y, best) end

-- 3. choose whom to label ---------------------------------------------------
local LI, LX, LO, LA, isLab = {}, {}, {}, {}, {}
local TO, TA = {}, {}
local function buy(i)
  if isLab[i] or oracle.spent() >= BUDGET then return end
  local g = oracle.label(i - 1)            -- oracle rows are 0-based
  isLab[i] = true
  if type(g["OVR+"]) == "number" and type(g["Age-"]) == "number" then
    TO[i], TA[i] = g["OVR+"], g["Age-"]
    LI[#LI+1], LX[#LX+1], LO[#LO+1], LA[#LA+1] = i, Z[i], g["OVR+"], g["Age-"]
  end end

local near, picked = {}, {}
local first = ezr.rand(N)
picked[first] = true; buy(first)
for i = 1, N do near[i] = dist2(Z[i], Z[first]) end
for _ = 2, DIVERSE do
  local tot = 0
  for i = 1, N do if not picked[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, N do
    if not picked[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = N, 1, -1 do if not picked[i] then pick = i; break end end end
  picked[pick] = true; buy(pick)
  for i = 1, N do
    local dd = dist2(Z[i], Z[pick])
    if dd < near[i] then near[i] = dd end end end
print(("diverse phase labelled %d players"):format(oracle.spent()))

local oLo, oHi, aLo, aHi
local function setRanges()
  oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
  for j = 1, #LO do
    oLo, oHi = math.min(oLo, LO[j]), math.max(oHi, LO[j])
    aLo, aHi = math.min(aLo, LA[j]), math.max(aHi, LA[j]) end end
local function d2h(ovr, age)
  local o = math.max(0, math.min(1, (ovr - oLo) / (oHi - oLo + 1e-9)))
  local a = math.max(0, math.min(1, (age - aLo) / (aHi - aLo + 1e-9)))
  return math.sqrt(((1 - o)^2 + a^2) / 2) end

print("first-pass models:")
setRanges()
local mO = tuned(LX, LO, "OVR+")
local mA = tuned(LX, LA, "Age-")
local cand = {}
for i = 1, N do
  if not isLab[i] then cand[#cand+1] = {i, d2h(mO(Z[i]), mA(Z[i]))} end end
table.sort(cand, function(a, b)
  if a[2] == b[2] then return a[1] < b[1] end
  return a[2] < b[2] end)
for _, c in ipairs(cand) do
  if oracle.spent() >= BUDGET then break end
  buy(c[1]) end
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

-- 4. score every pool player -------------------------------------------------
print("final models:")
setRanges()
mO = tuned(LX, LO, "OVR+")
mA = tuned(LX, LA, "Age-")
local S, PO, PA = {}, {}, {}
for i = 1, N do
  PO[i] = TO[i] or mO(Z[i])
  PA[i] = TA[i] or mA(Z[i])
  S[i]  = d2h(PO[i], PA[i]) end
local ss = {}
for i = 1, N do ss[i] = S[i] end
table.sort(ss)
local CUT = ss[math.max(1, math.floor(STARF * N))]
local star, nStars = {}, 0
for i = 1, N do
  star[i] = S[i] <= CUT
  if star[i] then nStars = nStars + 1 end end
print(("\nstar = d2h <= %.3f  (%d of %d pool players, the best %d%%)"):format(
  CUT, nStars, N, math.floor(STARF * 100 + 0.5)))

-- 5. rule search -------------------------------------------------------------
local conds = {}
for d = 1, D do
  local col = {}
  for i = 1, N do col[i] = V[i][d] end
  table.sort(col)
  local seen = {}
  for q = 1, 9 do
    local v = math.floor(col[math.max(1, math.floor(q / 10 * N))] + 0.5)
    if not seen[v] then
      seen[v] = true
      conds[#conds+1] = {d = d, op = ">=", v = v}
      conds[#conds+1] = {d = d, op = "<=", v = v} end end end

local function holds(c, i)
  local x = V[i][c.d]
  if c.op == ">=" then return x >= c.v end
  return x <= c.v end

local function measure(rows, c)
  local n, tp = 0, 0
  for _, i in ipairs(rows) do
    if holds(c, i) then
      n = n + 1
      if star[i] then tp = tp + 1 end end end
  return n, tp end

local function f1(n, tp) return 2 * tp / (n + nStars + 1e-9) end

local function covered(rule)
  local rows = {}
  for i = 1, N do
    local ok = true
    for _, c in ipairs(rule) do
      if not holds(c, i) then ok = false; break end end
    if ok then rows[#rows+1] = i end end
  return rows end

local function ruleKey(rule)
  local t = {}
  for _, c in ipairs(rule) do t[#t+1] = c.d .. c.op .. c.v end
  table.sort(t)
  return table.concat(t, "&") end

local all = {}
for i = 1, N do all[i] = i end
local beam = {{rule = {}, rows = all}}
local best, bestF = nil, -1
for depth = 1, 3 do
  local next, keys = {}, {}
  for _, b in ipairs(beam) do
    local used = {}
    for _, c in ipairs(b.rule) do used[c.d] = true end
    for _, c in ipairs(conds) do
      if not used[c.d] then
        local n, tp = measure(b.rows, c)
        if n >= MINCOV and n < #b.rows then
          local rule = ezr.copy(b.rule); rule[#rule+1] = c
          local k = ruleKey(rule)
          if not keys[k] then
            keys[k] = true
            next[#next+1] = {rule = rule, f = f1(n, tp), parent = b, c = c}
          end end end end end
  table.sort(next, function(a, b)
    if a.f == b.f then return ruleKey(a.rule) < ruleKey(b.rule) end
    return a.f > b.f end)
  beam = {}
  for j = 1, math.min(BEAM, #next) do
    local e = next[j]
    local rows = {}
    for _, i in ipairs(e.parent.rows) do
      if holds(e.c, i) then rows[#rows+1] = i end end
    beam[j] = {rule = e.rule, rows = rows}
    if e.f > bestF then best, bestF = e.rule, e.f end end
  if #beam == 0 then break end
  print(("  depth %d: best F1 so far %.3f"):format(depth, bestF)) end

-- prune conditions that do not earn their keep
local function ruleStats(rule, rows)
  rows = rows or covered(rule)
  local tp = 0
  for _, i in ipairs(rows) do if star[i] then tp = tp + 1 end end
  return #rows, tp end
local changed = true
while changed and #best > 1 do
  changed = false
  local n, tp = ruleStats(best)
  local f = f1(n, tp)
  for j = #best, 1, -1 do
    local r = {}
    for k, c in ipairs(best) do if k ~= j then r[#r+1] = c end end
    local n2, tp2 = ruleStats(r)
    if n2 >= MINCOV and f1(n2, tp2) >= f then
      best, changed = r, true; break end end end

-- 6. report --------------------------------------------------------------------
print("\nRULE OF THUMB: a future star if ALL of these hold:")
for _, c in ipairs(best) do
  print(("   %-20s %s %d"):format(XN[c.d], c.op, c.v)) end

local rows = covered(best)
local n, tp = ruleStats(best, rows)
print(("\non the 1,000-player pool (goals = model guesses, true where labelled):"))
print(("  rule picks %d players; %d are stars -> precision %.0f%%, recall %.0f%%, F1 %.2f")
  :format(n, tp, 100 * tp / math.max(1, n), 100 * tp / math.max(1, nStars), f1(n, tp)))
print(("  base rate of stars: %.0f%%"):format(100 * nStars / N))

local inO, inA, outO, outA = {}, {}, {}, {}
local labStars, labHit, labIn = 0, 0, 0
local inRule = {}
for _, i in ipairs(rows) do inRule[i] = true end
for _, i in ipairs(LI) do
  local s = d2h(TO[i], TA[i]) <= CUT
  if s then labStars = labStars + 1 end
  if inRule[i] then
    labIn = labIn + 1
    if s then labHit = labHit + 1 end
    inO[#inO+1], inA[#inA+1] = TO[i], TA[i]
  else outO[#outO+1], outA[#outA+1] = TO[i], TA[i] end end
local function avg(t)
  if #t == 0 then return 0 end
  local s = 0; for _, x in ipairs(t) do s = s + x end; return s / #t end
print(("\ncheck on the %d truly labelled players:"):format(#LI))
print(("  rule matches %d; %d of them are true stars (of %d stars labelled)")
  :format(labIn, labHit, labStars))
print(("  matched:     mean OVR+ %.1f, mean Age- %.1f  (n=%d)"):format(
  avg(inO), avg(inA), #inO))
print(("  not matched: mean OVR+ %.1f, mean Age- %.1f  (n=%d)"):format(
  avg(outO), avg(outA), #outO))
print(("labels spent: %d / %d"):format(oracle.spent(), BUDGET))

local parts = {}
for _, c in ipairs(best) do
  parts[#parts+1] = ('["%s", "%s", %d]'):format(XN[c.d], c.op, c.v) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
