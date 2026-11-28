-- step7.lua: "Show me the best trade-offs between how good a player is and
-- how young he is"
-- The answer is a Pareto front over the two goals: OVR+ (higher is better)
-- and Age- (lower is better). A player is on the front when no other
-- labelled player is both at least as good and at least as young, and
-- strictly better on one of the two.
-- Both goals cost labels, so the 50 labels are spent in three ways:
-- 1. 15 labels go to ezr's acquirer, which hunts for players that are
--    both good and young (low d2h). These seed the middle of the front.
-- 2. 10 labels go to the players with the highest free quality proxy
--    (mean of the best 3 face stats plus Reactions). These seed the
--    "best player, whatever his age" end of the front.
-- 3. The last 25 labels are spent in rounds of 5. Each round:
--      - fits ridge models for OVR+ and for Age- on the labelled players,
--        with lambda picked by 5-fold cross-validation;
--      - predicts both goals for every unlabelled player, with an
--        optimistic margin of half the cross-validation error;
--      - labels the players predicted to land furthest beyond the
--        current front. After each pick, its predicted point joins the
--        front, so the round's picks spread along the front.
-- The front is built only from true (bought) labels.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local FOCUS  = 15      -- labels spent by the acquirer
local TOPQ   = 10      -- labels spent on the best free quality proxy
local ROUND  = 5       -- labels per model-guided round

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local tbl    = ezr.Tbl{header}
local rowNo, n = {}, -1
for row in src do n = n + 1; rowNo[row] = n; tbl:add(row) end
tbl.model = oracle.model
print(("loaded %d players, %d free columns"):format(#tbl.rows, #tbl.cols.x))

local at = {}
for j, name in ipairs(header) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

local function num(v) return type(v) == "number" and v or nil end

local lab, seen = {}, {}
local function buy(r)
  if seen[r] or oracle.spent() >= BUDGET then return false end
  tbl:disty(r)          -- buys the label (fills r[OVR], r[AGE])
  seen[r] = true
  lab[#lab+1] = r
  return true
end

---------------------------------------------------------------- 1. acquirer
for _, r in ipairs(tbl:acquirer(FOCUS)) do
  if not seen[r] then seen[r] = true; lab[#lab+1] = r end
end
print(("acquirer labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

---------------------------------------------------------------- 2. best free proxy
local MAIN = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local colmu = {}
for _, c in ipairs(tbl.cols.x) do colmu[c.at] = c.mu end
local function cell(r, j) return num(r[j]) or colmu[j] or 0 end
local function proxy(r)
  local six = {}
  for _, nm in ipairs(MAIN) do six[#six+1] = cell(r, at[nm]) end
  table.sort(six, function(a, b) return a > b end)
  return (six[1] + six[2] + six[3]) / 3 + cell(r, at["Reactions"])
end
local byProxy = ezr.keysort(tbl.rows, function(r) return -proxy(r) end)
local got = 0
for _, r in ipairs(byProxy) do
  if got >= TOPQ then break end
  if buy(r) then got = got + 1 end
end
print(("labelled %d top-proxy players (spent=%d)"):format(got, oracle.spent()))

---------------------------------------------------------------- features
local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local function raw(r)
  local f = {}
  for _, c in ipairs(tbl.cols.x) do f[#f+1] = cell(r, c.at) end
  local six = {}
  for _, nm in ipairs(MAIN) do six[#six+1] = cell(r, at[nm]) end
  table.sort(six, function(a, b) return a > b end)
  f[#f+1] = six[1]
  f[#f+1] = (six[1] + six[2] + six[3]) / 3
  local g = 0
  for _, nm in ipairs(GK) do g = g + cell(r, at[nm]) end
  f[#f+1] = g / #GK
  return f
end
local D, fmu, fsd = 0, {}, {}
do
  local all = {}
  for i, r in ipairs(tbl.rows) do all[i] = raw(r) end
  D = #all[1]
  for d = 1, D do
    local s, s2 = 0, 0
    for _, f in ipairs(all) do s, s2 = s + f[d], s2 + f[d]^2 end
    fmu[d] = s / #all
    fsd[d] = math.sqrt(math.max(s2 / #all - fmu[d]^2, 0)) + 1e-9
  end
end
local fcache = {}
local function feats(r)
  if fcache[r] then return fcache[r] end
  local f, z = raw(r), {}
  for d = 1, D do z[d] = (f[d] - fmu[d]) / fsd[d] end
  fcache[r] = z
  return z
end

---------------------------------------------------------------- ridge
local function solve(A, b, m)
  for c = 1, m do
    local p = c
    for r = c+1, m do if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c+1, m do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, m do A[r][k] = A[r][k] - f * A[c][k] end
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

local function ridge(train, yat, lambda)
  local mx, my = {}, 0
  for d = 1, D do mx[d] = 0 end
  for _, r in ipairs(train) do
    local f = feats(r); my = my + r[yat]
    for d = 1, D do mx[d] = mx[d] + f[d] end
  end
  my = my / #train
  for d = 1, D do mx[d] = mx[d] / #train end
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0
    for q = 1, D do A[p][q] = (p == q) and lambda or 0 end
  end
  for _, r in ipairs(train) do
    local f, x = feats(r), {}
    for d = 1, D do x[d] = f[d] - mx[d] end
    local yy = r[yat] - my
    for p = 1, D do
      local xp = x[p]
      b[p] = b[p] + xp * yy
      local Ap = A[p]
      for q = 1, D do Ap[q] = Ap[q] + xp * x[q] end
    end
  end
  local w = solve(A, b, D)
  return function(r)
    local f, s = feats(r), my
    for d = 1, D do s = s + w[d] * (f[d] - mx[d]) end
    return s
  end
end

-- pick lambda by 5-fold CV; return fitted model and CV error (rmse)
local function fit(rows, yat)
  local folds = ezr.shuffle(rows)
  local bestL, bestE = nil, math.huge
  for _, lam in ipairs{1, 10, 30, 100} do
    local e = 0
    for f = 0, 4 do
      local train, test = {}, {}
      for j, r in ipairs(folds) do
        if (j - 1) % 5 == f then test[#test+1] = r else train[#train+1] = r end end
      local m = ridge(train, yat, lam)
      for _, r in ipairs(test) do e = e + (m(r) - r[yat])^2 end
    end
    e = math.sqrt(e / #folds)
    if e < bestE then bestL, bestE = lam, e end
  end
  return ridge(rows, yat, bestL), bestE, bestL
end

---------------------------------------------------------------- Pareto helpers
local function dominates(a, b)   -- points {o=, a=}
  return a.o >= b.o and a.a <= b.a and (a.o > b.o or a.a < b.a)
end
local function front(points)
  local out = {}
  for _, p in ipairs(points) do
    local dom = false
    for _, q in ipairs(points) do
      if q ~= p and dominates(q, p) then dom = true; break end end
    if not dom then out[#out+1] = p end
  end
  return out
end
local function labPoints()
  local t = {}
  for _, r in ipairs(lab) do
    if num(r[OVR]) and num(r[AGE]) then t[#t+1] = {o = r[OVR], a = r[AGE], r = r} end
  end
  return t
end

---------------------------------------------------------------- 3. model-guided rounds
local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  local mO, eO, lO = fit(lab, OVR)
  local mA, eA, lA = fit(lab, AGE)
  print(("round %d: %d labelled; OVR model rmse %.2f (l=%s), Age model rmse %.2f (l=%s)")
    :format(round, #lab, eO, tostring(lO), eA, tostring(lA)))
  local cands = {}
  for _, r in ipairs(tbl.rows) do
    if not seen[r] then
      local po, pa = mO(r), mA(r)
      cands[#cands+1] = {r = r, po = po, pa = pa,
                         oo = po + 0.5 * eO, oa = pa - 0.5 * eA}
    end
  end
  if #cands == 0 then break end
  local F = front(labPoints())
  local picks = 0
  while picks < ROUND and oracle.spent() < BUDGET do
    local best, bm = nil, -math.huge
    for _, c in ipairs(cands) do
      if not seen[c.r] and not c.taken then
        local m = math.huge
        for _, p in ipairs(F) do
          m = math.min(m, math.max((c.oo - p.o) / (eO + 1e-9),
                                   (p.a - c.oa) / (eA + 1e-9)))
        end
        if m > bm then best, bm = c, m end
      end
    end
    if not best then break end
    best.taken = true
    if buy(best.r) then picks = picks + 1 end
    F[#F+1] = {o = best.po, a = best.pa}   -- believe the prediction for now
    F = front(F)
  end
  if picks == 0 then break end
end
print(("labelled %d players in total (spent=%d of %d)"):format(
  #lab, oracle.spent(), BUDGET))

---------------------------------------------------------------- answer
local F = front(labPoints())
F = ezr.keysort(F, function(p) return -p.o * 1000 + p.a end)
print("\nbest trade-offs (Pareto front of labelled players; no one is both better and younger):")
print(("%4s %6s %5s %5s"):format("#", "row", "OVR", "Age"))
local rowsOut = {}
for j, p in ipairs(F) do
  rowsOut[j] = rowNo[p.r]
  print(("%4d %6d %5s %5s"):format(j, rowNo[p.r], tostring(p.o), tostring(p.a)))
end
print("\nread it top to bottom: each step down trades some rating for a younger player.")
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))
print('{"front": [' .. table.concat(rowsOut, ", ") .. ']}')
