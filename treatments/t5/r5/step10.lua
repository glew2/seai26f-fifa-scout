-- step10.lua : "Does our scouting method beat just picking players at random?"
-- Plan (one run, one budget of 50 labels, so both sides must share it):
--   1. RANDOM scout: pick 10 players uniformly at random and buy their goals.
--      These 10 are the random scout's picks. They also give an unbiased
--      view of what a typical player looks like.
--   2. OUR method gets the other 40 labels. It learns only from its own
--      labels, never from the random ones:
--        - 20 diverse players (k-means++ over standardized free columns),
--        - 4 rounds of 5: refit ridge models for OVR+ and Age- (lambda by
--          leave-one-out), then buy the unlabelled players predicted best.
--      Its 10 picks are the best 10 it verified with the oracle.
--   3. Both pick lists are scored on TRUE goals with one shared yardstick:
--      d2h = distance to heaven (high OVR, low Age), 0 = best, with ranges
--      taken from all 50 labelled players.
--   4. Compare: medians, ezr's same() test (cohen + cliffs + ks), and a
--      permutation test on the mean d2h. Verdict "yes" only if our picks
--      are better AND the gap is not noise.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local BUDGET  = 50
local NRAND   = 10
local DIVERSE = 20
local ROUND   = 5
local NPICK   = 10
local PERMS   = 2000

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

print(("loaded %d players, %d free columns"):format(N, D))

-- labels (shared cache; oracle re-asks are free anyway) ----------------------
local TO, TA, known = {}, {}, {}
local function buy(i)
  if known[i] then return true end
  if oracle.spent() >= BUDGET then return false end
  local g = oracle.label(i - 1)               -- oracle rows are 0-based
  known[i] = true
  if type(g["OVR+"]) == "number" and type(g["Age-"]) == "number" then
    TO[i], TA[i] = g["OVR+"], g["Age-"] end
  return true end

-- 2. the random scout -----------------------------------------------------------
local allIds = {}
for i = 1, N do allIds[i] = i end
local randPicks = {}
for _, i in ipairs(ezr.some(allIds, NRAND)) do
  buy(i)
  if TO[i] then randPicks[#randPicks+1] = i end end
print(("random scout labelled %d players"):format(oracle.spent()))

-- 3. our method --------------------------------------------------------------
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
  for p = 1, D do A[p], b[p] = {}, 0 end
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

local function tuned(X, Y)
  local best, bestErr = 30, math.huge
  for _, lam in ipairs{10, 30, 100} do
    local err = 0
    for i = 1, #X do
      local XX, YY = {}, {}
      for j = 1, #X do if j ~= i then XX[#XX+1], YY[#YY+1] = X[j], Y[j] end end
      err = err + math.abs(ridgeFit(XX, YY, lam)(X[i]) - Y[i]) end
    err = err / #X
    if err < bestErr then best, bestErr = lam, err end end
  return ridgeFit(X, Y, best), best, bestErr end

local M, isM = {}, {}       -- the method's own labelled players
local function take(i)
  if isM[i] then return end
  if not buy(i) then return end
  isM[i] = true
  if TO[i] then M[#M+1] = i end end

-- 3a. diverse seeding
local near = {}
local first = ezr.rand(N)
take(first)
for i = 1, N do near[i] = dist2(Z[i], Z[first]) end
local tries = 1
while tries < DIVERSE and oracle.spent() < BUDGET do
  tries = tries + 1
  local tot = 0
  for i = 1, N do if not isM[i] then tot = tot + near[i] end end
  local t, pick = ezr.rand() * tot, nil
  for i = 1, N do
    if not isM[i] then
      t = t - near[i]
      if t <= 0 then pick = i; break end end end
  if not pick then
    for i = N, 1, -1 do if not isM[i] then pick = i; break end end end
  if not pick then break end
  take(pick)
  for i = 1, N do
    local dd = dist2(Z[i], Z[pick])
    if dd < near[i] then near[i] = dd end end end
print(("method diverse phase: %d players (oracle spent %d)"):format(
  #M, oracle.spent()))

-- d2h with given ranges
local function d2hWith(oLo, oHi, aLo, aHi)
  return function(ovr, age)
    local o = math.max(0, math.min(1, (ovr - oLo) / (oHi - oLo + 1e-9)))
    local a = math.max(0, math.min(1, (age - aLo) / (aHi - aLo + 1e-9)))
    return math.sqrt(((1 - o)^2 + a^2) / 2) end end
local function rangesOf(ids)
  local oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
  for _, i in ipairs(ids) do
    oLo, oHi = math.min(oLo, TO[i]), math.max(oHi, TO[i])
    aLo, aHi = math.min(aLo, TA[i]), math.max(aHi, TA[i]) end
  return d2hWith(oLo, oHi, aLo, aHi) end

-- 3b. exploit rounds (method learns only from its own labels)
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local X, YO, YA = {}, {}, {}
  for _, i in ipairs(M) do X[#X+1], YO[#YO+1], YA[#YA+1] = Z[i], TO[i], TA[i] end
  local mO, lO, eO = tuned(X, YO)
  local mA, lA, eA = tuned(X, YA)
  local d2h = rangesOf(M)
  local cand = {}
  for i = 1, N do
    if not isM[i] then cand[#cand+1] = {i, d2h(mO(Z[i]), mA(Z[i]))} end end
  if #cand == 0 then break end
  table.sort(cand, function(a, b)
    if a[2] == b[2] then return a[1] < b[1] end
    return a[2] < b[2] end)
  local got = 0
  for _, c in ipairs(cand) do
    if got >= ROUND or oracle.spent() >= BUDGET then break end
    take(c[1]); got = got + 1 end
  print(("  round %d: OVR MAE %.2f (lam %s), Age MAE %.2f (lam %s); spent %d / %d")
    :format(round, eO, tostring(lO), eA, tostring(lA), oracle.spent(), BUDGET))
  if got == 0 or round > 20 then break end end

-- 4. score both on true goals, one yardstick ------------------------------------
local everyone = {}
for i = 1, N do if TO[i] then everyone[#everyone+1] = i end end
local D2H = rangesOf(everyone)
local function y(i) return D2H(TO[i], TA[i]) end

local ranked = ezr.keysort(M, y)
local ourPicks = {}
for j = 1, math.min(NPICK, #ranked) do ourPicks[j] = ranked[j] end

local function show(title, ids)
  print(("\n%s"):format(title))
  print(("  %5s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
  local s = ezr.keysort(ids, y)
  for _, i in ipairs(s) do
    print(("  %5d %5s %5s %6.3f"):format(i - 1, tostring(TO[i]),
      tostring(TA[i]), y(i))) end end
show("OUR method's 10 picks (verified by oracle):", ourPicks)
show("RANDOM scout's 10 picks:", randPicks)

local function list(ids, f)
  local t = {}
  for _, i in ipairs(ids) do t[#t+1] = f(i) end
  return t end
local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2 end
local function avg(t)
  local s = 0; for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0 end

local oursY, randY = list(ourPicks, y), list(randPicks, y)
local oursO, randO = list(ourPicks, function(i) return TO[i] end),
                     list(randPicks, function(i) return TO[i] end)
local oursA, randA = list(ourPicks, function(i) return TA[i] end),
                     list(randPicks, function(i) return TA[i] end)

print("\ncomparison (true goals):")
print(("  %-8s %10s %10s %10s"):format("", "med d2h", "mean OVR", "mean Age"))
print(("  %-8s %10.3f %10.1f %10.1f"):format("ours", median(oursY), avg(oursO), avg(oursA)))
print(("  %-8s %10.3f %10.1f %10.1f"):format("random", median(randY), avg(randO), avg(randA)))

-- how many random picks each of ours beats
local beats = 0
for _, a in ipairs(oursY) do
  for _, b in ipairs(randY) do if a < b then beats = beats + 1 end end end
print(("  our picks beat random picks in %.0f%% of head-to-head pairs"):format(
  100 * beats / math.max(1, #oursY * #randY)))

local so, sr = ezr.sorted(oursY), ezr.sorted(randY)
local same = ezr.same(so, sr)
print(("  cohen d=%.2f  cliffs=%.2f  ks=%.2f  -> %s"):format(
  ezr.cohen(so, sr), ezr.cliffs(so, sr), ezr.ks(so, sr),
  same and "statistically the same" or "a real difference"))

-- permutation test on mean d2h
local obs = avg(randY) - avg(oursY)
local both = {}
for _, v in ipairs(oursY) do both[#both+1] = v end
for _, v in ipairs(randY) do both[#both+1] = v end
local hits = 0
for _ = 1, PERMS do
  local s = ezr.shuffle(both)
  local a, b = 0, 0
  for j = 1, #oursY do a = a + s[j] end
  for j = #oursY + 1, #s do b = b + s[j] end
  if b / math.max(1, #s - #oursY) - a / math.max(1, #oursY) >= obs then
    hits = hits + 1 end end
local p = (hits + 1) / (PERMS + 1)
print(("  permutation test: mean d2h gap %.3f, one-sided p = %.4f"):format(obs, p))

local yes = median(oursY) < median(randY) and avg(oursY) < avg(randY)
            and not same and p < 0.05
print(("\nAnswer: %s"):format(yes
  and "YES - our method's picks are reliably younger/better than random picks."
  or  "NO - on this run our method's picks are not reliably better than random."))
print(("labels spent: %d / %d (%d random, %d by our method)"):format(
  oracle.spent(), BUDGET, #randPicks, #M))

local out = {}
for _, i in ipairs(ourPicks) do out[#out+1] = tostring(i - 1) end
print(('{"verdict": "%s", "picks": [%s]}'):format(
  yes and "yes" or "no", table.concat(out, ", ")))
