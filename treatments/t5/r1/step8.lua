-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- Plan (budget: at most 50 labels):
--   1. Label the 10 youngsters themselves. Then fill the rest of the budget
--      round-robin with each youngster's nearest unlabelled neighbours in
--      ezr's x-space, so every youngster has labelled look-alikes.
--   2. Model OVR+ as a linear function of the trainable attributes (the
--      sub-stats and GK stats). The six summary stats (PAC..PHY), Weak foot
--      and Skill moves are left out, because a player trains the
--      underlying skills, not the summaries.
--      a. Pick the ridge penalty by leave-one-out MAE on all labels.
--      b. For each youngster, fit a LOCALLY WEIGHTED ridge. Labels near him
--         count up to 5x more, so the slopes reflect players of his type
--         (a keeper's rating hangs on different stats than a striker's).
--   3. Expected gain of a stat = slope * headroom, where headroom is
--      min(10, 99 - current value). Keepers may only pick GK stats;
--      outfield players may not pick GK stats. Advice = the biggest gain.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local STEP   = 10
local KIDS   = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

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

local GKN = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local isGK = {}
for _, n in ipairs(GKN) do isGK[n] = true end
local SKIP = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1,
              ["Weak foot"]=1, ["Skill moves"]=1}

local function isKeeper(r)
  local s = 0
  for _, n in ipairs(GKN) do s = s + r[at[n]] end
  return s / #GKN >= 60
end

-- trainable feature columns
local feats = {}
for _, c in ipairs(tbl.cols.x) do
  if not SKIP[c.name] then feats[#feats+1] = c end
end
local D = #feats
local fmu, fsd = {}, {}
for j, c in ipairs(feats) do
  local num = ezr.Num()
  for _, r in ipairs(tbl.rows) do num:add(r[c.at]) end
  fmu[j], fsd[j] = num.mu, num:div() + 1e-9
end
local function feat(r)
  local f = {}
  for j, c in ipairs(feats) do f[j] = (r[c.at] - fmu[j]) / fsd[j] end
  return f
end

--------------------------------------------------------------------------
-- 1. labels: youngsters first, then their nearest neighbours round-robin
--------------------------------------------------------------------------
local labelled, isLab, ovrOf, ageOf = {}, {}, {}, {}
local function buy(r)
  if isLab[r] or oracle.spent() >= BUDGET then return false end
  local l = oracle.label(idx[r])
  ovrOf[r], ageOf[r] = l["OVR+"], l["Age-"]
  isLab[r] = true
  labelled[#labelled+1] = r
  return true
end

local kidRows, nbrs, ptr = {}, {}, {}
for k, i in ipairs(KIDS) do
  local r = tbl.rows[i + 1]
  kidRows[k] = r
  buy(r)
  local others = {}
  for _, q in ipairs(tbl.rows) do if q ~= r then others[#others+1] = q end end
  nbrs[k] = ezr.keysort(others, function(q) return tbl:distx(r, q) end)
  ptr[k] = 0
end
local progress = true
while oracle.spent() < BUDGET and progress do
  progress = false
  for k = 1, #KIDS do
    if oracle.spent() >= BUDGET then break end
    while ptr[k] < #nbrs[k] do
      ptr[k] = ptr[k] + 1
      if buy(nbrs[k][ptr[k]]) then progress = true; break end
    end
  end
end
print(("labelled %d players (spent %d of %d)"):format(#labelled, oracle.spent(), BUDGET))

--------------------------------------------------------------------------
-- 2. weighted ridge
--------------------------------------------------------------------------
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

-- returns intercept b0 and weights w (in standardized feature units)
local function ridgeFit(X, y, wt, lam, skip)
  local d = #X[1]
  local W, xm, ym = 0, {}, 0
  for j = 1, d do xm[j] = 0 end
  for i = 1, #X do if i ~= skip then
    local w = wt[i]
    W = W + w; ym = ym + w * y[i]
    for j = 1, d do xm[j] = xm[j] + w * X[i][j] end
  end end
  ym = ym / W
  for j = 1, d do xm[j] = xm[j] / W end
  local A, b = {}, {}
  for j = 1, d do
    A[j] = {}
    for k = 1, d do A[j][k] = 0 end
    A[j][j] = lam; b[j] = 0
  end
  for i = 1, #X do if i ~= skip then
    local w, c = wt[i], {}
    for j = 1, d do c[j] = X[i][j] - xm[j] end
    local yc = y[i] - ym
    for j = 1, d do
      local cj, Aj = w * c[j], A[j]
      b[j] = b[j] + cj * yc
      for k = j, d do Aj[k] = Aj[k] + cj * c[k] end
    end
  end end
  for j = 1, d do for k = 1, j - 1 do A[j][k] = A[k][j] end end
  local w = solve(A, b)
  local b0 = ym
  for j = 1, d do b0 = b0 - w[j] * xm[j] end
  return b0, w
end

local function predict(b0, w, f)
  local s = b0
  for j = 1, #f do s = s + w[j] * f[j] end
  return s
end

local X, Y, ones = {}, {}, {}
for i, r in ipairs(labelled) do X[i] = feat(r); Y[i] = ovrOf[r]; ones[i] = 1 end
local n = #labelled

local bestLam, bestMae = 10, math.huge
print("\nridge penalty by leave-one-out MAE (OVR+):")
for _, lam in ipairs({1, 3, 10, 30, 100}) do
  local err = 0
  for i = 1, n do
    local b0, w = ridgeFit(X, Y, ones, lam, i)
    err = err + math.abs(predict(b0, w, X[i]) - Y[i])
  end
  local mae = err / n
  print(("  lam=%-4s MAE %.2f"):format(ezr.show(lam), mae))
  if mae < bestMae then bestLam, bestMae = lam, mae end
end
do
  local mean, err = ezr.adds(Y).mu, 0
  for i = 1, n do err = err + math.abs(Y[i] - mean) end
  print(("  baseline (mean) MAE %.2f; chosen lam=%s"):format(err / n, ezr.show(bestLam)))
end

--------------------------------------------------------------------------
-- 3. advice per youngster
--------------------------------------------------------------------------
local advice = {}
print("\nadvice per youngster (gain = predicted OVR rise from +" .. STEP .. " points, capped at 99):")
for k, i in ipairs(KIDS) do
  local r = kidRows[k]
  local ds = {}
  for q, lr in ipairs(labelled) do ds[q] = tbl:distx(r, lr) end
  local sdist = ezr.sorted(ds)
  local h = sdist[math.floor(#sdist / 2) + 1] + 1e-9
  local wt = {}
  for q = 1, n do wt[q] = 1 + 4 * math.exp(-(ds[q] / h) ^ 2) end
  local b0, w = ridgeFit(X, Y, wt, bestLam, nil)
  local keeper = isKeeper(r)
  local gains = {}
  for j, c in ipairs(feats) do
    if (keeper and isGK[c.name]) or (not keeper and not isGK[c.name]) then
      local slope = w[j] / fsd[j]
      local room = math.max(0, math.min(STEP, 99 - r[c.at]))
      gains[#gains+1] = {name = c.name, gain = slope * room, v = r[c.at]}
    end
  end
  table.sort(gains, function(a, b)
    if a.gain ~= b.gain then return a.gain > b.gain end
    return a.name < b.name end)
  advice[k] = gains[1].name
  print(("row %4d  OVR %s  age %s  %s  model fit %.1f"):format(
    i, ezr.show(ovrOf[r]), ezr.show(ageOf[r]), keeper and "keeper  " or "outfield",
    predict(b0, w, feat(r))))
  for g = 1, math.min(3, #gains) do
    print(("    %d. %-20s now %3s  gain %+.2f"):format(
      g, gains[g].name, ezr.show(gains[g].v), gains[g].gain))
  end
end
print(("\nlabels spent %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for k, i in ipairs(KIDS) do
  out[#out+1] = ('"%d": "%s"'):format(i, advice[k])
end
print('{"advice": {' .. table.concat(out, ", ") .. '}}')
