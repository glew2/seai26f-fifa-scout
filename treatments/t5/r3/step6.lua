-- step6.lua : "Give me a simple rule of thumb for spotting a future star"
-- Strategy:
--   1) A "future star" is a player who is both highly rated (high OVR+) and
--      young (low Age-). We score each player by d2h (distance to heaven,
--      0 = best) and call the best quarter of the labelled players "stars".
--   2) Labels are spent in two stages:
--        a) 30 labels spread evenly over a free quality proxy (the mean of
--           the top-3 face stats). This covers weak and strong players.
--        b) Two ridge regressions (OVR+ and Age-) are fitted on those labels
--           to predict d2h for all 1000 players. The 20 best predicted
--           players are labelled next, so likely stars get labels too.
--   3) Each candidate condition is one free column, compared with <= or >=
--      to a rounded decile of that column over all 1000 players.
--   4) A beam search finds a rule of at most 3 conditions (all must hold)
--      that best separates stars from the rest of the labelled players
--      (F1 score; at least 3 players must be covered). A longer rule must
--      beat a shorter one clearly, so the rule stays simple.
--   5) The rule is then applied to all 1000 players, and their predicted
--      d2h is compared with everyone else's as a sanity check.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local BUDGET  = 50
local STAGE_A = 30
local STARF   = 0.25
local MAXC    = 3
local BEAM    = 30
local MINSUP  = 3
local EPS     = 0.02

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
  local v = r[at[name]]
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

---------------------------------------------------------------- stage A labels
local lab, seen = {}, {}
local function buy(i)            -- i is a 0-based row number
  if seen[i] then return end
  seen[i] = true
  local g = oracle.label(i)
  lab[#lab+1] = {i = i, row = rows[i+1], ovr = g["OVR+"], age = g["Age-"]}
end

local order = {}
for i = 1, #rows do order[i] = {i = i - 1, p = FEAT[i][7]} end
table.sort(order, function(x, y)
  if x.p == y.p then return x.i < y.i end
  return x.p < y.p end)
for k = 0, STAGE_A - 1 do
  local pos = math.floor(k * (#order - 1) / (STAGE_A - 1) + 0.5) + 1
  buy(order[pos].i)
end
print(("stage A: %d labels spread over the quality proxy"):format(oracle.spent()))

---------------------------------------------------------------- stage B labels
local function models()
  local X, YO, YA = {}, {}, {}
  for _, p in ipairs(lab) do
    X[#X+1] = FEAT[p.i + 1]; YO[#YO+1] = p.ovr; YA[#YA+1] = p.age
  end
  return bestRidge(X, YO, "OVR+"), bestRidge(X, YA, "Age-"), YO, YA
end

print("surrogate models from stage A:")
local pO, pA, YO, YA = models()
local nO, nA = ezr.adds(YO), ezr.adds(YA)
local function d2hWith(no, na, o, a)
  local x = 1 - no:norm(o)
  local y = na:norm(a)
  return math.sqrt((x*x + y*y) / 2) end

local pred = {}
for i = 1, #rows do
  pred[i] = d2hWith(nO, nA, pO(FEAT[i]), pA(FEAT[i]))
end
local cand = {}
for i = 1, #rows do if not seen[i-1] then cand[#cand+1] = i end end
table.sort(cand, function(a, b)
  if pred[a] == pred[b] then return a < b end
  return pred[a] < pred[b] end)
for j = 1, #cand do
  if oracle.spent() >= BUDGET then break end
  buy(cand[j] - 1)
end
print(("stage B: labels spent now %d (best predicted d2h first)"):format(oracle.spent()))

print("surrogate models refit on all labels:")
pO, pA, YO, YA = models()
nO, nA = ezr.adds(YO), ezr.adds(YA)
for i = 1, #rows do
  pred[i] = d2hWith(nO, nA, pO(FEAT[i]), pA(FEAT[i]))
end

---------------------------------------------------------------- who is a star
for _, p in ipairs(lab) do p.d2h = d2hWith(nO, nA, p.ovr, p.age) end
table.sort(lab, function(a, b)
  if a.d2h == b.d2h then return a.i < b.i end
  return a.d2h < b.d2h end)
local nstar = math.max(1, math.ceil(STARF * #lab))
for j, p in ipairs(lab) do p.star = j <= nstar end
print(("\nstars: best %d of %d labelled players by d2h (d2h <= %.3f)")
      :format(nstar, #lab, lab[nstar].d2h))
print(("%6s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
for j = 1, nstar do
  local p = lab[j]
  print(("%6d %5s %5s %6.3f"):format(p.i, ezr.show(p.ovr), ezr.show(p.age), p.d2h))
end

---------------------------------------------------------------- candidate conditions
local conds = {}
for j, name in ipairs(header) do
  if not name:find"[+-]$" then
    local vals = {}
    for _, r in ipairs(rows) do
      if type(r[j]) == "number" then vals[#vals+1] = r[j] end
    end
    table.sort(vals)
    if #vals > 10 then
      local done = {}
      for q = 1, 9 do
        local v = vals[math.max(1, math.floor(q * #vals / 10))]
        v = math.floor(v + 0.5)
        if not done[v] then
          done[v] = true
          conds[#conds+1] = {name = name, at = j, op = ">=", v = v}
          conds[#conds+1] = {name = name, at = j, op = "<=", v = v}
        end
      end
    end
  end
end

local function holds(c, r)
  local v = r[c.at]
  if type(v) ~= "number" then return false end
  if c.op == ">=" then return v >= c.v else return v <= c.v end
end

for _, c in ipairs(conds) do
  c.hit = {}
  for k, p in ipairs(lab) do c.hit[k] = holds(c, p.row) end
end

local function score(rule)
  local tp, fp, fn = 0, 0, 0
  for k, p in ipairs(lab) do
    local ok = true
    for _, c in ipairs(rule) do
      if not c.hit[k] then ok = false; break end
    end
    if ok and p.star then tp = tp + 1
    elseif ok then fp = fp + 1
    elseif p.star then fn = fn + 1 end
  end
  if tp + fp < MINSUP or tp == 0 then return -1, tp, fp, fn end
  local prec, rec = tp / (tp + fp), tp / (tp + fn)
  return 2 * prec * rec / (prec + rec), tp, fp, fn
end

local function ruleKey(rule)
  local s = {}
  for _, c in ipairs(rule) do s[#s+1] = c.name .. c.op .. c.v end
  table.sort(s)
  return table.concat(s, "&")
end

---------------------------------------------------------------- beam search
local best, bestS = nil, -math.huge
local beam = {{}}
for depth = 1, MAXC do
  local nxt, keys = {}, {}
  for _, rule in ipairs(beam) do
    local used = {}
    for _, c in ipairs(rule) do used[c.name] = true end
    for _, c in ipairs(conds) do
      if not used[c.name] then
        local r = {}
        for _, x in ipairs(rule) do r[#r+1] = x end
        r[#r+1] = c
        local key = ruleKey(r)
        if not keys[key] then
          keys[key] = true
          local s = score(r)
          if s > 0 then nxt[#nxt+1] = {rule = r, s = s, key = key} end
        end
      end
    end
  end
  table.sort(nxt, function(a, b)
    if a.s ~= b.s then return a.s > b.s end
    return a.key < b.key end)
  beam = {}
  for j = 1, math.min(BEAM, #nxt) do beam[#beam+1] = nxt[j].rule end
  if nxt[1] then
    local need = best and (bestS + EPS) or -math.huge
    if nxt[1].s > need then best, bestS = nxt[1].rule, nxt[1].s end
  end
  if #beam == 0 then break end
end

---------------------------------------------------------------- report
local function fmt(v)
  if v % 1 == 0 then return ("%d"):format(v) end
  return ("%g"):format(v)
end

print("\nRule of thumb (all conditions must hold):")
if not best then
  print("  (no rule found)")
  print('{"rule": []}')
  return
end
for j, c in ipairs(best) do
  print(("  %s %s %s %s"):format(j == 1 and "IF " or "AND", c.name, c.op, fmt(c.v)))
end
print("  THEN this player is worth watching as a future star")

local s, tp, fp, fn = score(best)
print(("\non the %d labelled players: F1=%.2f  stars caught %d/%d  false alarms %d  precision %.2f")
      :format(#lab, s, tp, tp + fn, fp, tp / math.max(1, tp + fp)))
print(("(base rate: %.0f%% of labelled players are stars)"):format(100 * nstar / #lab))

local inS, outS = {}, {}
for i, r in ipairs(rows) do
  local ok = true
  for _, c in ipairs(best) do if not holds(c, r) then ok = false; break end end
  if ok then inS[#inS+1] = pred[i] else outS[#outS+1] = pred[i] end
end
local function mean(t)
  local x = 0; for _, v in ipairs(t) do x = x + v end
  return #t > 0 and x / #t or 0 end
print(("\non all %d players: rule picks %d; mean predicted d2h %.3f for picks vs %.3f for the rest")
      :format(#rows, #inS, mean(inS), mean(outS)))
print("(lower d2h = higher rated and younger. Caveat: learned from 50 labels.)")

local parts = {}
for _, c in ipairs(best) do
  parts[#parts+1] = ('["%s", "%s", %s]'):format(c.name, c.op, fmt(c.v))
end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
