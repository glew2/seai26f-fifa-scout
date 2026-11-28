-- step7.lua: "Show me the best trade-offs between how good a player is and
-- how young he is"
-- Answer: the Pareto front over (OVR+ high, Age- low). A player is on the
-- front if no other labelled player is both at least as good and at least
-- as young, and strictly better on one of the two.
-- Plan (budget: at most 50 labels):
--   1. Spend 20 labels by COVERAGE (greedy farthest-point in ezr x-space),
--      so the models below see the whole range of players.
--   2. Run rounds of 10 labels each until the budget is spent:
--        a. fit predictors for OVR+ and Age- from the free columns (ridge
--           with several penalties, or kNN), each chosen by leave-one-out
--           MAE;
--        b. predict both goals for every unlabelled player, then peel the
--           predicted Pareto layers (non-dominated sorting);
--        c. label the players in the first layers. When a layer is larger
--           than the slots left, pick evenly along it so the whole front
--           gets covered.
--   3. The answer is the true Pareto front of all labelled players.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local INIT   = 20
local ROUND  = 10

ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(PATH))
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local ovrAt, ageAt = at["OVR+"], at["Age-"]

for _, r in ipairs(tbl.rows) do
  for _, c in ipairs(tbl.cols.x) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end
local P = #tbl.rows

--------------------------------------------------------------------------
-- labelling bookkeeping
--------------------------------------------------------------------------
local labelled, isLab = {}, {}
local function buy(r)
  if isLab[r] then return end
  local l = oracle.label(idx[r])
  r[ovrAt], r[ageAt] = l["OVR+"], l["Age-"]
  isLab[r] = true
  labelled[#labelled+1] = r
end

--------------------------------------------------------------------------
-- 1. coverage picks
--------------------------------------------------------------------------
local near = {}
for k = 1, P do near[k] = math.huge end
local function update(r)
  for j = 1, P do
    local d = tbl:distx(tbl.rows[j], r)
    if d < near[j] then near[j] = d end
  end
end
local cent = {}
for _, c in ipairs(tbl.cols.x) do cent[c.at] = c:mid() end
for _, y in ipairs(tbl.cols.y) do cent[y.at] = "?" end
local seed, sd = 1, math.huge
for k, r in ipairs(tbl.rows) do
  local d = tbl:distx(cent, r)
  if d < sd then seed, sd = k, d end
end
buy(tbl.rows[seed]); update(tbl.rows[seed])
while #labelled < INIT do
  local far, fd = nil, -1
  for k = 1, P do
    if not isLab[tbl.rows[k]] and near[k] > fd then far, fd = k, near[k] end
  end
  if not far then break end
  buy(tbl.rows[far]); update(tbl.rows[far])
end
print(("coverage phase: labelled %d (spent %d of %d)")
      :format(#labelled, oracle.spent(), BUDGET))

--------------------------------------------------------------------------
-- features + models
--------------------------------------------------------------------------
local SIX = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK  = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}

local function feats(r)
  local v, s = {}, {}
  for k, nm in ipairs(SIX) do v[k] = r[at[nm]]; s[k] = v[k] end
  table.sort(s, function(a, b) return a > b end)
  local f = {}
  for k = 1, 6 do f[#f+1] = v[k] end
  f[#f+1] = s[1]
  f[#f+1] = (s[1] + s[2] + s[3]) / 3
  f[#f+1] = (v[1]+v[2]+v[3]+v[4]+v[5]+v[6]) / 6
  local g = 0
  for _, nm in ipairs(GK) do g = g + r[at[nm]] end
  f[#f+1] = g / #GK
  for _, c in ipairs(tbl.cols.x) do f[#f+1] = r[c.at] end
  return f
end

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
local F = {}
for k, r in ipairs(tbl.rows) do F[r] = feat(r) end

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

local function knn(rows, ys, r, k, skip)
  local t = {}
  for i, c in ipairs(rows) do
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

-- choose a predictor for one goal by leave-one-out MAE
local function build(goal, verbose)
  local rows, ys, X = {}, {}, {}
  for i, r in ipairs(labelled) do
    rows[i] = r; ys[i] = r[goal]; X[i] = F[r]
  end
  local n = #rows
  local cands = {}
  for _, lam in ipairs({1, 3, 10, 30, 100, 300}) do
    local err = 0
    for i = 1, n do err = err + math.abs(ridgeFit(X, ys, lam, i)(X[i]) - ys[i]) end
    cands[#cands+1] = {mae = err / n, name = ("ridge lam=%s"):format(ezr.show(lam)),
      make = function()
        local f = ridgeFit(X, ys, lam, nil)
        return function(r) return f(F[r]) end end}
  end
  for _, k in ipairs({1, 3, 5}) do
    local err = 0
    for i = 1, n do err = err + math.abs(knn(rows, ys, rows[i], k, i) - ys[i]) end
    cands[#cands+1] = {mae = err / n, name = ("knn k=%d"):format(k),
      make = function() return function(r) return knn(rows, ys, r, k, nil) end end}
  end
  local mean = ezr.adds(ys).mu
  local err = 0
  for i = 1, n do err = err + math.abs(ys[i] - mean) end
  cands[#cands+1] = {mae = err / n, name = "mean",
    make = function() return function() return mean end end}
  table.sort(cands, function(a, b) return a.mae < b.mae end)
  if verbose then
    print(("  %-5s model %-14s LOO MAE %.2f (n=%d)")
          :format(tbl.cols.names[goal], cands[1].name, cands[1].mae, n))
  end
  return cands[1].make()
end

--------------------------------------------------------------------------
-- Pareto helpers (maximize o, minimize a)
--------------------------------------------------------------------------
local function dominates(p, q)
  return p.o >= q.o and p.a <= q.a and (p.o > q.o or p.a < q.a)
end

local function nondominated(items)
  local front, rest = {}, {}
  for i, p in ipairs(items) do
    local dom = false
    for j, q in ipairs(items) do
      if i ~= j and dominates(q, p) then dom = true; break end
    end
    if dom then rest[#rest+1] = p else front[#front+1] = p end
  end
  return front, rest
end

-- pick k items evenly spaced along a front (sorted by a)
local function spread(items, k)
  table.sort(items, function(x, y)
    if x.a ~= y.a then return x.a < y.a end
    return x.o > y.o end)
  if #items <= k then return items end
  local out, used = {}, {}
  for j = 0, k - 1 do
    local pos = 1 + math.floor(j * (#items - 1) / math.max(1, k - 1) + 0.5)
    while used[pos] and pos < #items do pos = pos + 1 end
    while used[pos] and pos > 1 do pos = pos - 1 end
    if not used[pos] then used[pos] = true; out[#out+1] = items[pos] end
  end
  return out
end

--------------------------------------------------------------------------
-- 2. rounds: model -> predicted fronts -> label
--------------------------------------------------------------------------
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  print(("\nround %d:"):format(round))
  local predO = build(ovrAt, true)
  local predA = build(ageAt, true)
  local items = {}
  for _, r in ipairs(tbl.rows) do
    if not isLab[r] then items[#items+1] = {r = r, o = predO(r), a = predA(r)} end
  end
  -- known points also compete: a candidate dominated by a real label
  -- is less interesting, so seed the peel with labelled players
  local known = {}
  for _, r in ipairs(labelled) do known[#known+1] = {r = r, o = r[ovrAt], a = r[ageAt]} end
  local kfront = nondominated(known)
  local cand = {}
  for _, p in ipairs(items) do
    local dom = false
    for _, q in ipairs(kfront) do
      if dominates(q, p) then dom = true; break end
    end
    if not dom then cand[#cand+1] = p end
  end
  if #cand < ROUND then cand = items end   -- fall back to everyone
  local slots = math.min(ROUND, BUDGET - oracle.spent())
  local picked = 0
  local rest = cand
  while picked < slots and #rest > 0 do
    local front
    front, rest = nondominated(rest)
    for _, p in ipairs(spread(front, slots - picked)) do
      buy(p.r); picked = picked + 1
    end
  end
  if picked == 0 then break end
  print(("  labelled %d more (spent %d of %d)"):format(picked, oracle.spent(), BUDGET))
end

--------------------------------------------------------------------------
-- 3. the true front over labelled players
--------------------------------------------------------------------------
local pts = {}
for _, r in ipairs(labelled) do pts[#pts+1] = {r = r, o = r[ovrAt], a = r[ageAt]} end
local front = nondominated(pts)
table.sort(front, function(x, y)
  if x.a ~= y.a then return x.a < y.a end
  return x.o > y.o end)

print(("\nBest trade-offs between quality and youth (%d labelled players, %d on the front):")
      :format(#pts, #front))
print("youngest first; each step older buys a higher rating")
print(("%6s %6s %6s"):format("row", "OVR+", "Age-"))
for _, p in ipairs(front) do
  print(("%6d %6s %6s"):format(idx[p.r], ezr.show(p.o), ezr.show(p.a)))
end
local on, oa = ezr.Num(), ezr.Num()
for _, p in ipairs(pts) do on:add(p.o); oa:add(p.a) end
print(("\nall labelled: mean OVR %.1f, mean age %.1f"):format(on.mu, oa.mu))
print(("labels spent %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for _, p in ipairs(front) do out[#out+1] = tostring(idx[p.r]) end
print('{"front": [' .. table.concat(out, ", ") .. ']}')
