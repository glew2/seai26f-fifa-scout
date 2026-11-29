-- step8.lua : "Which one stat should this youngster work on to raise his
--              rating the most?"
-- Strategy:
--   1) Trainable stats are the detailed attribute columns (Acceleration ..
--      Aggression, plus the GK skills). The six face stats (PAC..PHY) are
--      left out because they are summaries of those attributes. Weak foot
--      and Skill moves are left out because they are on a different scale.
--   2) The 50 labels are spent in three parts:
--        a) the 10 youngsters themselves,
--        b) their nearest look-alikes on the free columns, taken in turn
--           until 35 labels are spent. Similar players usually play the same
--           role, so they show which stats drive the rating for that role,
--        c) 15 players spread over a free quality proxy (the mean of the
--           top-3 face stats). This keeps the model anchored for all levels.
--   3) For each youngster, fit a locally weighted ridge regression of OVR+
--      on the trainable stats. Labelled players close to him count more
--      (Gaussian kernel on standardized free columns). Lambda is chosen by
--      leave-one-out error. The fit is bagged over 30 bootstrap resamples.
--   4) The expected gain of a stat is its slope times a realistic training
--      step (+5 points, capped at 99). Negative slopes count as zero gain.
--      The stat with the highest mean gain is the advice. The share of
--      bootstrap fits that agree is printed as a confidence.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local BUDGET  = 50
local NEIGHB  = 35
local STEP    = 5
local BAGS    = 30
local YOUNG   = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(PATH)
local header = src()
local rows   = {}
for r in src do rows[#rows+1] = r end
local at = {}
for j, name in ipairs(header) do at[name] = j end

local FACE = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local isFace = {}
for _, n in ipairs(FACE) do isFace[n] = true end

local free, stats = {}, {}
for j, name in ipairs(header) do
  if not name:find"[+-]$" then
    free[#free+1] = j
    if not isFace[name] and name ~= "Weak foot" and name ~= "Skill moves" then
      stats[#stats+1] = j
    end
  end
end

-- column means and sds over all 1000 players (fill "?" with the mean)
local cmu, csd = {}, {}
for _, j in ipairs(free) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[j]) == "number" then s, n = s + r[j], n + 1 end
  end
  cmu[j] = n > 0 and s / n or 0
  local v = 0
  for _, r in ipairs(rows) do
    if type(r[j]) == "number" then v = v + (r[j] - cmu[j])^2 end
  end
  csd[j] = math.sqrt(v / math.max(1, n - 1))
  if csd[j] < 1e-9 then csd[j] = 1 end
end
local function get(r, j)
  local v = r[j]
  if type(v) ~= "number" then v = cmu[j] end
  return v
end

-- standardized free columns, for distances
local Z = {}
for i, r in ipairs(rows) do
  local z = {}
  for k, j in ipairs(free) do z[k] = (get(r, j) - cmu[j]) / csd[j] end
  Z[i] = z
end
local function dist(a, b)              -- 1-based row indexes
  local s, za, zb = 0, Z[a], Z[b]
  for k = 1, #za do local d = za[k] - zb[k]; s = s + d * d end
  return math.sqrt(s / #za)
end

local X = {}                            -- trainable stats per row
for i, r in ipairs(rows) do
  local x = {}
  for k, j in ipairs(stats) do x[k] = get(r, j) end
  X[i] = x
end

---------------------------------------------------------------- labels
local lab, seen = {}, {}
local function buy(i)                   -- 0-based row
  if seen[i] or oracle.spent() >= BUDGET then return end
  seen[i] = true
  local g = oracle.label(i)
  lab[#lab+1] = {i = i, ovr = g["OVR+"], age = g["Age-"]}
end

-- a) the youngsters
for _, q in ipairs(YOUNG) do buy(q) end
print(("labels on the youngsters: %d"):format(oracle.spent()))

-- b) nearest look-alikes, round robin
local near = {}
for _, q in ipairs(YOUNG) do
  local t = {}
  for i = 1, #rows do
    if i ~= q + 1 then t[#t+1] = {i = i - 1, d = dist(q + 1, i)} end
  end
  table.sort(t, function(a, b)
    if a.d ~= b.d then return a.d < b.d end
    return a.i < b.i end)
  near[q] = {list = t, pos = 0}
end
local progress = true
while oracle.spent() < NEIGHB and progress do
  progress = false
  for _, q in ipairs(YOUNG) do
    if oracle.spent() >= NEIGHB then break end
    local nb = near[q]
    while nb.pos < #nb.list do
      nb.pos = nb.pos + 1
      local i = nb.list[nb.pos].i
      if not seen[i] then buy(i); progress = true; break end
    end
  end
end
print(("labels after look-alikes: %d"):format(oracle.spent()))

-- c) spread over the quality proxy
local order = {}
for i, r in ipairs(rows) do
  local f = {}
  for _, n in ipairs(FACE) do f[#f+1] = get(r, at[n]) end
  table.sort(f, function(a, b) return a > b end)
  order[i] = {i = i - 1, p = (f[1] + f[2] + f[3]) / 3}
end
table.sort(order, function(a, b)
  if a.p ~= b.p then return a.p < b.p end
  return a.i < b.i end)
local need = BUDGET - oracle.spent()
for k = 0, need - 1 do
  if oracle.spent() >= BUDGET then break end
  local pos = math.floor(k * (#order - 1) / math.max(1, need - 1) + 0.5) + 1
  local p = pos
  while p <= #order and seen[order[p].i] do p = p + 1 end
  if p > #order then
    p = pos
    while p >= 1 and seen[order[p].i] do p = p - 1 end
  end
  if p >= 1 and p <= #order then buy(order[p].i) end
end
print(("labels spent: %d"):format(oracle.spent()))

---------------------------------------------------------------- weighted ridge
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
      if f ~= 0 then
        for k = c, n + 1 do M[r][k] = M[r][k] - f * M[c][k] end
      end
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

-- pts: list of {x=, y=, w=}. Returns raw-scale slopes and a predictor.
local function fit(pts, lambda)
  local k = #pts[1].x
  local W = 0
  for _, p in ipairs(pts) do W = W + p.w end
  local mu, sd = {}, {}
  for j = 1, k do
    local s = 0
    for _, p in ipairs(pts) do s = s + p.w * p.x[j] end
    mu[j] = s / W
    local v = 0
    for _, p in ipairs(pts) do v = v + p.w * (p.x[j] - mu[j])^2 end
    sd[j] = math.sqrt(v / W)
    if sd[j] < 1e-6 then sd[j] = 1 end
  end
  local ym = 0
  for _, p in ipairs(pts) do ym = ym + p.w * p.y end
  ym = ym / W
  local A, b = {}, {}
  for r = 1, k do
    A[r] = {}
    for c = 1, k do A[r][c] = (r == c) and lambda or 0 end
    b[r] = 0
  end
  for _, p in ipairs(pts) do
    local z = {}
    for j = 1, k do z[j] = (p.x[j] - mu[j]) / sd[j] end
    for r = 1, k do
      local wz = p.w * z[r]
      if wz ~= 0 then
        local Ar = A[r]
        for c = 1, k do Ar[c] = Ar[c] + wz * z[c] end
        b[r] = b[r] + wz * (p.y - ym)
      end
    end
  end
  local w = solve(A, b)
  local slope = {}
  for j = 1, k do slope[j] = w[j] / sd[j] end
  return slope, function(x)
    local y = ym
    for j = 1, k do y = y + slope[j] * (x[j] - mu[j]) end
    return y
  end
end

---------------------------------------------------------------- pick lambda
local LAMBDAS = {1, 3, 10, 30, 100}
local bestL, bestE = 10, math.huge
print("\nleave-one-out MAE of OVR+ by ridge lambda:")
for _, L in ipairs(LAMBDAS) do
  local err = 0
  for a = 1, #lab do
    local pts = {}
    for b2, p in ipairs(lab) do
      if b2 ~= a then pts[#pts+1] = {x = X[p.i + 1], y = p.ovr, w = 1} end
    end
    local _, f = fit(pts, L)
    err = err + math.abs(f(X[lab[a].i + 1]) - lab[a].ovr)
  end
  err = err / #lab
  print(("  lambda=%-4s MAE=%.2f"):format(tostring(L), err))
  if err < bestE then bestL, bestE = L, err end
end
print(("chosen lambda=%s"):format(tostring(bestL)))

---------------------------------------------------------------- advice
local byRow = {}
for _, p in ipairs(lab) do byRow[p.i] = p end

local function gains(slope, x)
  local g = {}
  for k = 1, #stats do
    local room = math.max(0, math.min(STEP, 99 - x[k]))
    g[k] = math.max(0, slope[k]) * room
  end
  return g
end
local function argmax(t, tie)
  local b = 1
  for k = 2, #t do
    if t[k] > t[b] or (t[k] == t[b] and tie and tie[k] > tie[b]) then b = k end
  end
  return b
end

local advice = {}
print(("\nexpected OVR+ gain from +%d points in one stat (capped at 99):"):format(STEP))
for _, q in ipairs(YOUNG) do
  local qi = q + 1
  local x  = X[qi]
  local ds = {}
  for _, p in ipairs(lab) do ds[#ds+1] = dist(qi, p.i + 1) end
  local sds = ezr.sorted(ds)
  local h = math.max(1e-3, sds[math.floor(#sds / 2) + 1])
  local pts = {}
  for k, p in ipairs(lab) do
    pts[k] = {x = X[p.i + 1], y = p.ovr,
              w = math.max(0.02, math.exp(-(ds[k] / h)^2))}
  end

  local slope0 = fit(pts, bestL)
  local mean, votes = {}, {}
  for k = 1, #stats do mean[k], votes[k] = 0, 0 end
  for b = 1, BAGS do
    local bag = {}
    for j = 1, #pts do bag[j] = pts[ezr.rand(#pts)] end
    local s = fit(bag, bestL)
    local g = gains(s, x)
    for k = 1, #stats do mean[k] = mean[k] + g[k] / BAGS end
    votes[argmax(g)] = votes[argmax(g)] + 1
  end
  local g0 = gains(slope0, x)
  local best = argmax(mean, g0)
  if mean[best] <= 0 then best = argmax(slope0) end
  advice[q] = header[stats[best]]

  local p = byRow[q]
  print(("\nrow %d  (OVR %s, age %s)"):format(q,
        p and ezr.show(p.ovr) or "?", p and ezr.show(p.age) or "?"))
  local idx = {}
  for k = 1, #stats do idx[k] = k end
  table.sort(idx, function(a, b)
    if mean[a] ~= mean[b] then return mean[a] > mean[b] end
    return a < b end)
  print(("  %-20s %5s %6s %6s"):format("stat", "now", "gain", "votes"))
  for j = 1, 3 do
    local k = idx[j]
    print(("  %-20s %5s %6.2f %5.0f%%"):format(header[stats[k]],
          ezr.show(x[k]), mean[k], 100 * votes[k] / BAGS))
  end
  print(("  -> work on: %s"):format(advice[q]))
end
print("\n(Caveat: slopes learned from 50 labelled players, weighted toward"
   .. " look-alikes; association, not a training guarantee.)")

local parts = {}
for _, q in ipairs(YOUNG) do
  parts[#parts+1] = ('"%d": "%s"'):format(q, advice[q])
end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
