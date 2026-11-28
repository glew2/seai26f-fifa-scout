-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- "This youngster" is each of 10 given rows of scout1000.csv.
-- Approach:
-- 1. Spend the 50 labels:
--      - 10 on the youngsters themselves, so each local model is anchored
--        on the player it advises;
--      - 20 on their nearest neighbours by ezr's distx, 2 per youngster.
--        Players of the same type share the same rating formula;
--      - 20 on diverse players, picked farthest-first, for global coverage.
-- 2. For each youngster, fit a locally weighted ridge regression of OVR+
--    on the trainable attributes. A Gaussian kernel on distx gives nearby
--    players more weight. Lambda is picked by weighted leave-one-out error.
--    The face stats (PAC..PHY) are left out, because they are built from
--    the detailed attributes. Weak foot and Skill moves are left out too,
--    because they are not trainable stats.
-- 3. Simulate training: raise each attribute by STEP points, capped at 99.
--    The predicted OVR gain decides. The stat with the largest gain is
--    the advice.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local BUDGET  = 50
local TARGETS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local NEAR    = 2      -- neighbour labels per youngster
local STEP    = 5      -- points of training simulated per stat
local LAMBDAS = {3, 10, 30}

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local tbl    = ezr.Tbl{header}
for row in src do tbl:add(row) end
print(("loaded %d players, %d free columns"):format(#tbl.rows, #tbl.cols.x))

local at = {}
for j, name in ipairs(header) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

local function num(v) return type(v) == "number" and v or nil end

local SKIP = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1,
              ["Weak foot"]=1, ["Skill moves"]=1}
local fcols = {}
for _, c in ipairs(tbl.cols.x) do
  if not SKIP[c.name] then fcols[#fcols+1] = c end
end
local D = #fcols

local function cell(r, c) return num(r[c.at]) or c.mu end
local function feats(r)
  local z = {}
  for d, c in ipairs(fcols) do z[d] = (cell(r, c) - c.mu) / (c:div() + 1e-9) end
  return z
end

---------------------------------------------------------------- 1. labels
local Y, lab, seen = {}, {}, {}
local function buy(i)        -- i is a 1-based index into tbl.rows
  local r = tbl.rows[i]
  if seen[r] or oracle.spent() >= BUDGET then return false end
  local got = oracle.label(i - 1)
  r[OVR], r[AGE] = got["OVR+"], got["Age-"]
  seen[r] = true
  Y[r] = got["OVR+"]
  lab[#lab+1] = r
  return true
end

local rowIdx = {}
for i, r in ipairs(tbl.rows) do rowIdx[r] = i end

for _, t in ipairs(TARGETS) do buy(t + 1) end
print(("labelled the %d youngsters (spent=%d)"):format(#TARGETS, oracle.spent()))

-- nearest neighbours, round robin over the youngsters
local nearLists = {}
for k, t in ipairs(TARGETS) do
  local me = tbl.rows[t + 1]
  local others = {}
  for _, r in ipairs(tbl.rows) do if r ~= me then others[#others+1] = r end end
  nearLists[k] = ezr.keysort(others, function(r) return tbl:distx(me, r) end)
end
for k = 1, #TARGETS do
  local got, j = 0, 0
  while got < NEAR and j < #nearLists[k] do
    j = j + 1
    if buy(rowIdx[nearLists[k][j]]) then got = got + 1 end
  end
end
print(("labelled neighbours too (spent=%d)"):format(oracle.spent()))

-- farthest-first for the rest
while oracle.spent() < BUDGET do
  local unl = {}
  for _, r in ipairs(tbl.rows) do if not seen[r] then unl[#unl+1] = r end end
  if #unl == 0 then break end
  local best, bd = nil, -1
  for _, r in ipairs(ezr.some(unl, 200)) do
    local m = math.huge
    for _, l in ipairs(lab) do m = math.min(m, tbl:distx(r, l)) end
    if m > bd then best, bd = r, m end
  end
  buy(rowIdx[best])
end
print(("labelled %d players in total (spent=%d of %d)"):format(
  #lab, oracle.spent(), BUDGET))

local F = {}
for _, r in ipairs(lab) do F[r] = feats(r) end

---------------------------------------------------------------- 2. weighted ridge
local function solve(A, b, m)
  for c = 1, m do
    local p = c
    for r = c+1, m do if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c+1, m do
      local f = A[r][c] / piv
      if f ~= 0 then
        local Ar, Ac = A[r], A[c]
        for k = c, m do Ar[k] = Ar[k] - f * Ac[k] end
        b[r] = b[r] - f * b[c]
      end
    end
  end
  local x = {}
  for c = m, 1, -1 do
    local s = b[c]
    for k = c+1, m do s = s - A[c][k] * x[k] end
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[c] = s / piv
  end
  return x
end

-- train: list of rows; W: row -> weight
local function ridge(train, W, lambda)
  local sw, mx, my = 0, {}, 0
  for d = 1, D do mx[d] = 0 end
  for _, r in ipairs(train) do
    local w, f = W[r], F[r]
    sw, my = sw + w, my + w * Y[r]
    for d = 1, D do mx[d] = mx[d] + w * f[d] end
  end
  my = my / sw
  for d = 1, D do mx[d] = mx[d] / sw end
  local scale = #train / sw          -- weights sum to #train
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0
    for q = 1, D do A[p][q] = (p == q) and lambda or 0 end
  end
  for _, r in ipairs(train) do
    local w, f, x = W[r] * scale, F[r], {}
    for d = 1, D do x[d] = f[d] - mx[d] end
    local yy = Y[r] - my
    for p = 1, D do
      local wx = w * x[p]
      b[p] = b[p] + wx * yy
      local Ap = A[p]
      for q = 1, D do Ap[q] = Ap[q] + wx * x[q] end
    end
  end
  local beta = solve(A, b, D)
  local function predict(f)
    local s = my
    for d = 1, D do s = s + beta[d] * (f[d] - mx[d]) end
    return s
  end
  return predict, beta
end

---------------------------------------------------------------- 3. advice
local advice, report = {}, {}
print(("\nper youngster: local model, then +%d points on each stat (cap 99):"):format(STEP))
for _, t in ipairs(TARGETS) do
  local me = tbl.rows[t + 1]
  -- kernel weights
  local ds = {}
  for _, r in ipairs(lab) do if r ~= me then ds[#ds+1] = tbl:distx(me, r) end end
  table.sort(ds)
  local bw = ds[math.floor(#ds / 2) + 1] + 1e-9
  local W = {}
  for _, r in ipairs(lab) do
    local d = tbl:distx(me, r)
    W[r] = math.exp(-(d / bw)^2) + 1e-3
  end
  -- lambda by weighted LOO over the 15 heaviest points
  local heavy = ezr.slice(ezr.keysort(lab, function(r) return -W[r] end), 1, 15)
  local bestL, bestE = LAMBDAS[1], math.huge
  for _, lam in ipairs(LAMBDAS) do
    local e, sw = 0, 0
    for _, h in ipairs(heavy) do
      local train = {}
      for _, r in ipairs(lab) do if r ~= h then train[#train+1] = r end end
      local pred = ridge(train, W, lam)
      e, sw = e + W[h] * math.abs(pred(F[h]) - Y[h]), sw + W[h]
    end
    e = e / sw
    if e < bestE then bestL, bestE = lam, e end
  end
  local pred, beta = ridge(lab, W, bestL)
  -- simulate training each stat
  local gains = {}
  for d, c in ipairs(fcols) do
    local v = cell(me, c)
    local dv = math.max(0, math.min(99, v + STEP) - v)
    gains[#gains+1] = {name = c.name, gain = beta[d] * dv / (c:div() + 1e-9), v = v}
  end
  gains = ezr.keysort(gains, function(g) return -g.gain end)
  advice[t] = gains[1].name
  print(("row %4d  OVR %s  Age %s  (lambda %s, weighted LOO MAE %.2f, fit %.1f)"):format(
    t, tostring(me[OVR]), tostring(me[AGE]), tostring(bestL), bestE, pred(F[me])))
  for j = 1, 3 do
    local g = gains[j]
    print(("     %d. %-20s now %5.1f  predicted OVR gain %+.2f"):format(
      j, g.name, g.v, g.gain))
  end
  report[#report+1] = ('"%d": "%s"'):format(t, advice[t])
end

print("\nanswer: the one stat each youngster should work on")
for _, t in ipairs(TARGETS) do print(("  row %4d -> %s"):format(t, advice[t])) end
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))
print('{"advice": {' .. table.concat(report, ", ") .. '}}')
