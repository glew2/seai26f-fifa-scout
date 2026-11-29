-- step10.lua : "Does our scouting method beat just picking players at random?"
-- Strategy:
--   1) The 50 labels are split into two parts:
--        a) RANDOM: 20 players drawn at random from all 1000 players. This is
--           the "pick at random" baseline. It is also a fair, unbiased
--           sample of the whole squad, so it sets the scale for d2h.
--        b) METHOD: up to 30 labels go to our scouting method (from steps 6
--           and 7). First 15 players are spread over a free quality proxy
--           (the mean of the top-3 face stats). Then ridge regressions for
--           OVR+ and Age- predict d2h for every player. The best predicted
--           players are labelled in rounds of 5, with a refit after each
--           round. The method only learns from its own labels.
--   2) The method picks the 10 best players it labelled (by true d2h,
--      distance to heaven: 0 = high OVR and young age).
--   3) The 10 method picks are compared with the 20 random players on true
--      d2h, OVR+ and Age-. We use medians, Cliff's delta, and ezr.same()
--      (cohen + cliffs + ks). A second, harder check compares the picks
--      with the best 10 of the random players.
--   4) Verdict "yes" if the method's picks have a lower median d2h than the
--      random players and ezr says the two groups are NOT the same.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local BUDGET  = 50
local NRAND   = 20
local STAGE_A = 15
local ROUND   = 5
local NPICK   = 10

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(PATH)
local header = src()
local rows   = {}
for r in src do rows[#rows+1] = r end
local at = {}
for j, name in ipairs(header) do at[name] = j end

local FACE  = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local EXTRA = {"Reactions","Composure","Ball Control","Stamina",
               "Acceleration","Sprint Speed","Agility","Strength"}
local colmean = {}
local function cmean(name)
  if colmean[name] == nil then
    local s, n = 0, 0
    for _, r in ipairs(rows) do
      local v = r[at[name]]
      if type(v) == "number" then s, n = s + v, n + 1 end
    end
    colmean[name] = n > 0 and s / n or 0
  end
  return colmean[name]
end
local function get(r, name)
  local v = at[name] and r[at[name]]
  if type(v) ~= "number" then v = cmean(name) end
  return v
end

local function features(r)
  local f, face, s = {}, {}, 0
  for _, n in ipairs(FACE) do
    local v = get(r, n)
    face[#face+1] = v; f[#f+1] = v; s = s + v
  end
  table.sort(face, function(x, y) return x > y end)
  f[#f+1] = (face[1] + face[2] + face[3]) / 3
  f[#f+1] = face[1]
  f[#f+1] = s / 6
  for _, n in ipairs(EXTRA) do f[#f+1] = get(r, n) end
  return f
end

local FEAT = {}
for i, r in ipairs(rows) do FEAT[i] = features(r) end

---------------------------------------------------------------- ridge
local function solve(A, b)
  local n, M = #b, {}
  for r = 1, n do
    M[r] = {}
    for c = 1, n do M[r][c] = A[r][c] end
    M[r][n+1] = b[r]
  end
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(M[r][c]) > math.abs(M[p][c]) then p = r end end
    M[c], M[p] = M[p], M[c]
    local piv = M[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c + 1, n do
      local f = M[r][c] / piv
      for k = c, n + 1 do M[r][k] = M[r][k] - f * M[c][k] end
    end
  end
  local x = {}
  for r = n, 1, -1 do
    local s = M[r][n+1]
    for k = r + 1, n do s = s - M[r][k] * x[k] end
    local d = M[r][r]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    x[r] = s / d
  end
  return x
end

local function fit(X, Y, idxs, lambda)
  local k = #X[1]
  local mu, sd = {}, {}
  for j = 1, k do
    local s = 0
    for _, i in ipairs(idxs) do s = s + X[i][j] end
    mu[j] = s / #idxs
    local v = 0
    for _, i in ipairs(idxs) do v = v + (X[i][j] - mu[j])^2 end
    sd[j] = math.sqrt(v / math.max(1, #idxs - 1))
    if sd[j] < 1e-9 then sd[j] = 1 end
  end
  local ym = 0
  for _, i in ipairs(idxs) do ym = ym + Y[i] end
  ym = ym / #idxs
  local A, b = {}, {}
  for r = 1, k do
    A[r] = {}
    for c = 1, k do A[r][c] = (r == c) and lambda or 0 end
    b[r] = 0
  end
  for _, i in ipairs(idxs) do
    local z = {}
    for j = 1, k do z[j] = (X[i][j] - mu[j]) / sd[j] end
    for r = 1, k do
      for c = 1, k do A[r][c] = A[r][c] + z[r] * z[c] end
      b[r] = b[r] + z[r] * (Y[i] - ym)
    end
  end
  local w = solve(A, b)
  return function(f)
    local y = ym
    for j = 1, k do y = y + w[j] * (f[j] - mu[j]) / sd[j] end
    return y
  end
end

local function bestRidge(X, Y, name)
  local bestL, bestE = 1, math.huge
  for _, L in ipairs({0.1, 0.3, 1, 3, 10, 30, 100}) do
    local err = 0
    for i = 1, #X do
      local idxs = {}
      for j = 1, #X do if j ~= i then idxs[#idxs+1] = j end end
      err = err + math.abs(fit(X, Y, idxs, L)(X[i]) - Y[i])
    end
    err = err / #X
    if err < bestE then bestL, bestE = L, err end
  end
  print(("  %-5s ridge: lambda=%s  LOO MAE=%.2f"):format(name, tostring(bestL), bestE))
  local all = {}
  for i = 1, #X do all[i] = i end
  local f = fit(X, Y, all, bestL)
  local lo, hi = math.huge, -math.huge
  for _, y in ipairs(Y) do lo, hi = math.min(lo, y), math.max(hi, y) end
  return function(feat) return math.max(lo - 3, math.min(hi + 3, f(feat))) end
end

---------------------------------------------------------------- labels
local cache = {}                 -- 0-based row -> {i, ovr, age}
local function buy(i)
  if cache[i] then return cache[i] end
  if oracle.spent() >= BUDGET then return nil end
  local g = oracle.label(i)
  cache[i] = {i = i, ovr = g["OVR+"], age = g["Age-"]}
  return cache[i]
end

-- a) the random baseline
local all = {}
for i = 1, #rows do all[i] = i - 1 end
local randRows = ezr.some(all, NRAND)
local randLab = {}
for _, i in ipairs(randRows) do randLab[#randLab+1] = buy(i) end
print(("random baseline: %d players labelled at random"):format(#randLab))

-- b) the scouting method
local mlab, mseen = {}, {}
local function mbuy(i)
  if mseen[i] then return false end
  local p = buy(i)
  if not p then return false end
  mseen[i] = true
  mlab[#mlab+1] = p
  return true
end

local order = {}
for i = 1, #rows do order[i] = {i = i - 1, p = FEAT[i][7]} end
table.sort(order, function(x, y)
  if x.p == y.p then return x.i < y.i end
  return x.p < y.p end)
for k = 0, STAGE_A - 1 do
  local pos = math.floor(k * (#order - 1) / (STAGE_A - 1) + 0.5) + 1
  mbuy(order[pos].i)
end
print(("method stage A: %d players spread over the quality proxy (spent %d)")
      :format(#mlab, oracle.spent()))

local function d2hWith(no, na, o, a)
  local x = 1 - no:norm(o)
  local y = na:norm(a)
  return math.sqrt((x*x + y*y) / 2) end

local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  print(("method stage B, round %d surrogates:"):format(round))
  local X, YO, YA = {}, {}, {}
  for _, p in ipairs(mlab) do
    X[#X+1] = FEAT[p.i + 1]; YO[#YO+1] = p.ovr; YA[#YA+1] = p.age
  end
  local pO, pA = bestRidge(X, YO, "OVR+"), bestRidge(X, YA, "Age-")
  local nO, nA = ezr.adds(YO), ezr.adds(YA)
  local cand = {}
  for i = 1, #rows do
    if not mseen[i - 1] then
      cand[#cand+1] = {i = i - 1, d = d2hWith(nO, nA, pO(FEAT[i]), pA(FEAT[i]))}
    end
  end
  table.sort(cand, function(a, b)
    if a.d ~= b.d then return a.d < b.d end
    return a.i < b.i end)
  local got = 0
  for _, c in ipairs(cand) do
    if got >= ROUND or oracle.spent() >= BUDGET then break end
    if mbuy(c.i) then got = got + 1 end
  end
  print(("  labelled %d best-predicted players (spent %d)"):format(got, oracle.spent()))
  if got == 0 then break end
end
print(("method labelled %d players; total labels spent %d")
      :format(#mlab, oracle.spent()))

---------------------------------------------------------------- true d2h
-- the random sample is an unbiased view of the squad: it sets the scale
local RO, RA = {}, {}
for _, p in ipairs(randLab) do RO[#RO+1] = p.ovr; RA[#RA+1] = p.age end
local nO, nA = ezr.adds(RO), ezr.adds(RA)
for _, p in pairs(cache) do p.d2h = d2hWith(nO, nA, p.ovr, p.age) end

local function byD2h(t)
  local s = {}
  for _, p in ipairs(t) do s[#s+1] = p end
  table.sort(s, function(a, b)
    if a.d2h ~= b.d2h then return a.d2h < b.d2h end
    return a.i < b.i end)
  return s
end

local picks = {}
local ms = byD2h(mlab)
for j = 1, math.min(NPICK, #ms) do picks[#picks+1] = ms[j] end
local rs = byD2h(randLab)
local randTop = {}
for j = 1, math.min(NPICK, #rs) do randTop[#randTop+1] = rs[j] end

---------------------------------------------------------------- compare
local function field(t, k)
  local u = {}; for _, p in ipairs(t) do u[#u+1] = p[k] end; return u end
local function mean(t)
  local s = 0; for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0 end
local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2 end
-- signed cliffs: +1 when every a value is below every b value
local function below(a, b)
  local gt, lt = 0, 0
  for _, x in ipairs(a) do for _, y in ipairs(b) do
    if x < y then gt = gt + 1 elseif x > y then lt = lt + 1 end end end
  return (gt - lt) / math.max(1, #a * #b) end

print(("\nMethod's %d picks (true labels; d2h 0 = best):"):format(#picks))
print(("%4s %6s %5s %5s %6s"):format("#", "row", "OVR", "Age", "d2h"))
for j, p in ipairs(picks) do
  print(("%4d %6d %5s %5s %6.3f"):format(j, p.i, ezr.show(p.ovr), ezr.show(p.age), p.d2h))
end

local function report(name, a, b)
  local da, db = field(a, "d2h"), field(b, "d2h")
  local sa, sb = ezr.sorted(da), ezr.sorted(db)
  local same = ezr.same(sa, sb)
  print(("\n%s"):format(name))
  print(("  %-14s %4s %8s %8s %8s"):format("group", "n", "med d2h", "med OVR", "med Age"))
  print(("  %-14s %4d %8.3f %8.1f %8.1f"):format("method picks", #a, median(da),
        median(field(a, "ovr")), median(field(a, "age"))))
  print(("  %-14s %4d %8.3f %8.1f %8.1f"):format("random", #b, median(db),
        median(field(b, "ovr")), median(field(b, "age"))))
  print(("  cliffs (method better) = %.2f  cohen d = %.2f  ezr.same = %s")
        :format(below(da, db), ezr.cohen(sa, sb), tostring(same)))
  return median(da) < median(db) and not same
end

local win1 = report(("Test 1: method picks vs %d players picked at random"):format(#randLab),
                    picks, randLab)
local win2 = report(("Test 2 (harder): method picks vs the best %d of the random players")
                    :format(#randTop), picks, randTop)

local d = {method = field(picks, "d2h"), random = field(randLab, "d2h"),
           randomTop = field(randTop, "d2h")}
local rk = ezr.ranks(d, false)
print("\nezr ranks on d2h (0 = best; ties share a rank):")
for _, k in ipairs(ezr.keys(rk.ranks)) do
  print(("  %-10s rank %d  median d2h %.3f"):format(k, rk.ranks[k], median(d[k])))
end

local yes = win1
print("\nAnswer: " .. (yes
  and "YES - our scouting method finds clearly better (higher rated, younger) players than random picks."
  or  "NO - our scouting method's picks are not clearly better than random picks."))
print(("(Harder test vs the best of the random draw: %s. Caveat: one run, 50 labels.)")
      :format(win2 and "method still wins" or "not a clear win"))

local strs = {}
for _, p in ipairs(picks) do strs[#strs+1] = tostring(p.i) end
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": ['
      .. table.concat(strs, ", ") .. ']}')
