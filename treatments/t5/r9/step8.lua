-- step8.lua : "Which one stat should this youngster work on to raise
--              his rating the most?"
-- Youngsters: scout1000.csv rows 8, 263, 311, 398, 433, 443, 466, 477,
-- 501, 899.
-- Plan (at most 50 oracle labels):
--   1. Standardise the free columns of the 1,000 scout rows. Missing
--      cells get the column mean.
--   2. Spend the labels where they help most:
--        a. the 10 youngsters themselves (their current OVR),
--        b. the 2 nearest unlabelled players to each youngster (20),
--           so each local model has similar players to learn from,
--        c. the rest on the row nearest each k-means centre, so the
--           models still see the whole space.
--   3. Pick one global ridge penalty by leave-one-out MAE.
--   4. For each youngster, fit a LOCAL ridge regression for OVR+ in
--      which labelled players are weighted by how similar they are to
--      him (Gaussian kernel). The local slopes say how much OVR moves
--      per point of each stat, for players like him.
--   5. Candidate stats are the trainable detailed attributes. The
--      summary face stats (PAC..PHY), weak foot and skill moves are
--      not candidates. Goalkeepers only get GK stats (plus Reactions);
--      outfield players never get GK stats.
--   6. Gain = slope * realistic improvement (+10 points, capped at
--      99). The stat with the largest predicted gain is the advice.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local BUDGET  = 50
local YOUNG   = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local NEAR    = 2
local STEP    = 10
local MAXSTAT = 99

ezr.srand(ezr.the.seed)

-- 1. Load the data.
local header, rows = nil, {}
for row in ezr.csv(PATH) do
  if not header then header = row else rows[#rows+1] = row end
end
local N = #rows

local xat, ovrAt = {}, nil
for at, name in ipairs(header) do
  if name == "OVR+" then ovrAt = at end
  if not name:find"[+-]$" then xat[#xat+1] = at end
end
local P = #xat

local colMean, colSd = {}, {}
for c, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[at]) == "number" then s, n = s + r[at], n + 1 end
  end
  local m = n > 0 and s / n or 0
  local v = 0
  for _, r in ipairs(rows) do
    if type(r[at]) == "number" then v = v + (r[at] - m)^2 end
  end
  colMean[c] = m
  colSd[c] = math.sqrt(v / math.max(1, n - 1))
  if colSd[c] < 1e-9 then colSd[c] = 1 end
end
local function cell(r, c)
  local v = r[xat[c]]
  if type(v) == "number" then return v end
  return colMean[c]
end

local Z = {}
for j, r in ipairs(rows) do
  local z = {}
  for c = 1, P do z[c] = (cell(r, c) - colMean[c]) / colSd[c] end
  Z[j] = z
end
local function d2(a, b)
  local s = 0
  for c = 1, P do local d = a[c] - b[c]; s = s + d * d end
  return s
end

-- 2. Labels.
local labO, labList = {}, {}
local function buy(j)
  if labO[j] ~= nil then return true end
  if oracle.spent() >= BUDGET then return false end
  local got = oracle.label(j - 1)
  if type(got["OVR+"]) == "number" then
    labO[j] = got["OVR+"]; labList[#labList+1] = j
  else
    labO[j] = false
  end
  return true
end

-- 2a. The youngsters.
for _, r in ipairs(YOUNG) do buy(r + 1) end
print(("labelled the %d youngsters (spent=%d)"):format(#YOUNG, oracle.spent()))

-- 2b. Their nearest neighbours.
for _, r in ipairs(YOUNG) do
  local j0 = r + 1
  local cand = {}
  for j = 1, N do
    if labO[j] == nil then cand[#cand+1] = {j = j, d = d2(Z[j], Z[j0])} end
  end
  cand = ezr.keysort(cand, function(p) return p.d end)
  for k = 1, math.min(NEAR, #cand) do buy(cand[k].j) end
end
print(("plus nearest neighbours (spent=%d)"):format(oracle.spent()))

-- 2c. k-means coverage with whatever budget is left.
local K = BUDGET - oracle.spent()
if K > 0 then
  local idxs = {}
  for j = 1, N do idxs[j] = j end
  local cent = {}
  for _, j in ipairs(ezr.some(idxs, K)) do cent[#cent+1] = ezr.copy(Z[j]) end
  local assign = {}
  for _ = 1, 10 do
    for j = 1, N do
      local best, bd = 1, math.huge
      for k = 1, #cent do
        local d = d2(Z[j], cent[k])
        if d < bd then best, bd = k, d end
      end
      assign[j] = best
    end
    for k = 1, #cent do
      local s, n = {}, 0
      for c = 1, P do s[c] = 0 end
      for j = 1, N do
        if assign[j] == k then
          n = n + 1
          for c = 1, P do s[c] = s[c] + Z[j][c] end
        end
      end
      if n > 0 then for c = 1, P do cent[k][c] = s[c] / n end end
    end
  end
  for k = 1, #cent do
    local best, bd = nil, math.huge
    for j = 1, N do
      if labO[j] == nil then
        local d = d2(Z[j], cent[k])
        if d < bd then best, bd = j, d end
      end
    end
    if best then buy(best) end
  end
end
print(("plus k-means coverage: %d labelled players (spent=%d)")
      :format(#labList, oracle.spent()))

-- 3/4. Weighted ridge regression.
local function solve(A, b, n)
  for i = 1, n do
    local piv = i
    for r = i + 1, n do
      if math.abs(A[r][i]) > math.abs(A[piv][i]) then piv = r end
    end
    A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
    local d = A[i][i]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    for r = i + 1, n do
      local f = A[r][i] / d
      if f ~= 0 then
        for c = i, n do A[r][c] = A[r][c] - f * A[i][c] end
        b[r] = b[r] - f * b[i]
      end
    end
  end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for c = i + 1, n do s = s - A[i][c] * w[c] end
    local d = A[i][i]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    w[i] = s / d
  end
  return w
end

-- returns predictor and slope vector (per z-unit)
local function ridgeFit(xs, ys, lambda, ws)
  local n = #xs
  local W, xm, ym = 0, {}, 0
  for c = 1, P do xm[c] = 0 end
  for i = 1, n do
    local wi = ws and ws[i] or 1
    W = W + wi
    ym = ym + wi * ys[i]
    for c = 1, P do xm[c] = xm[c] + wi * xs[i][c] end
  end
  ym = ym / W
  for c = 1, P do xm[c] = xm[c] / W end
  local A, b = {}, {}
  for r = 1, P do
    A[r] = {}
    for c = 1, P do A[r][c] = 0 end
    A[r][r] = lambda; b[r] = 0
  end
  for i = 1, n do
    local wi = ws and ws[i] or 1
    local xc = {}
    for c = 1, P do xc[c] = xs[i][c] - xm[c] end
    local yc = ys[i] - ym
    for r = 1, P do
      local xr = wi * xc[r]
      if xr ~= 0 then
        local Ar = A[r]
        for c = 1, P do Ar[c] = Ar[c] + xr * xc[c] end
        b[r] = b[r] + xr * yc
      end
    end
  end
  local w = solve(A, b, P)
  return function(z)
    local s = ym
    for c = 1, P do s = s + w[c] * (z[c] - xm[c]) end
    return s
  end, w
end

local X, Y = {}, {}
for _, j in ipairs(labList) do X[#X+1] = Z[j]; Y[#Y+1] = labO[j] end

local function loo(lam)
  local err = 0
  for i = 1, #X do
    local xs, ys = {}, {}
    for j = 1, #X do
      if j ~= i then xs[#xs+1] = X[j]; ys[#ys+1] = Y[j] end
    end
    local f = ridgeFit(xs, ys, lam)
    err = err + math.abs(f(X[i]) - Y[i])
  end
  return err / #X
end

print("\nglobal ridge penalty (leave-one-out MAE on OVR+):")
local LAM, bestErr = 10, math.huge
for _, lam in ipairs{1, 3, 10, 30, 100, 300} do
  local e = loo(lam)
  print(("  lambda=%-4s MAE=%.3f"):format(tostring(lam), e))
  if e < bestErr then LAM, bestErr = lam, e end
end
print(("chosen lambda=%s"):format(tostring(LAM)))

-- 5. Candidate stats.
local skip = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1,
              ["Weak foot"]=1, ["Skill moves"]=1}
local gkC, outC = {}, {}
for c, at in ipairs(xat) do
  local name = header[at]
  if not skip[name] then
    if name:find"^GK" then gkC[#gkC+1] = c else outC[#outC+1] = c end
  end
end
local function isGK(j)
  local g, o = 0, 0
  for _, c in ipairs(gkC) do g = g + cell(rows[j], c) end
  for _, c in ipairs(outC) do o = o + cell(rows[j], c) end
  return g / math.max(1, #gkC) > o / math.max(1, #outC) + 15
end

-- 6. Advice per youngster.
local advice, order = {}, {}
print("\nadvice (local model: slope per stat point, gain for +"
      .. STEP .. " points, capped at " .. MAXSTAT .. "):")
for _, r in ipairs(YOUNG) do
  local j0 = r + 1
  local ds = {}
  for i, x in ipairs(X) do ds[i] = math.sqrt(d2(x, Z[j0])) end
  local srt = ezr.sorted(ds)
  local h = math.max(1e-6, srt[math.floor(#srt / 2) + 1] * 0.75)
  local ws = {}
  for i = 1, #X do ws[i] = 0.05 + math.exp(-(ds[i] / h)^2 / 2) end
  local f, w = ridgeFit(X, Y, LAM, ws)

  local gk = isGK(j0)
  local cands = {}
  if gk then
    for _, c in ipairs(gkC) do cands[#cands+1] = c end
    for _, c in ipairs(outC) do
      if header[xat[c]] == "Reactions" then cands[#cands+1] = c end
    end
  else
    cands = outC
  end

  local bestC, bestGain = nil, -math.huge
  for _, c in ipairs(cands) do
    local v = cell(rows[j0], c)
    local up = math.max(0, math.min(STEP, MAXSTAT - v))
    local gain = (w[c] / colSd[c]) * up
    if gain > bestGain then bestC, bestGain = c, gain end
  end
  local name = header[xat[bestC]]
  advice[tostring(r)] = name
  order[#order+1] = r
  print(("  row %4d (%s, OVR %s, model says %.1f): work on %-20s now %3s  -> +%.2f OVR")
        :format(r, gk and "GK" or "outfield", tostring(labO[j0]), f(Z[j0]),
                name, tostring(rows[j0][xat[bestC]]), bestGain))
end
print(("(labels spent=%d)"):format(oracle.spent()))

local parts = {}
for _, r in ipairs(order) do
  parts[#parts+1] = ('"%d": "%s"'):format(r,
    (advice[tostring(r)]:gsub('"', '\\"')))
end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
