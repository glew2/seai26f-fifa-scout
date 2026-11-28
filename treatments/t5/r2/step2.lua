-- step2.lua: "Guess a player's overall rating from his stats"
-- 1. Pick 50 diverse players to label: k-means (k=50) on the free columns,
--    then label the real player nearest each centroid.
-- 2. Fit models on the labelled players: ridge regression over position-aware
--    features, and a kNN. Leave-one-out error picks the model (or a blend).
-- 3. Predict OVR+ for the 200 players in guess_reports.csv.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local GUESS  = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local function load(file)
  local src, rows = ezr.csv(file), {}
  local header = src()
  for r in src do rows[#rows+1] = r end
  return header, rows
end

local header, rows = load(FILE)
local _, grows     = load(GUESS)
print(("loaded %d players to learn from, %d players to guess"):format(#rows, #grows))

local at, free = {}, {}
for j, name in ipairs(header) do
  at[name] = j
  if not name:find"[+-]$" then free[#free+1] = j end
end

---------------------------------------------------------------- column stats (over both files; free columns only)
local mu, sd = {}, {}
for _, j in ipairs(free) do
  local n, s, s2 = 0, 0, 0
  for _, set in ipairs{rows, grows} do
    for _, r in ipairs(set) do
      local v = r[j]
      if type(v) == "number" then n, s, s2 = n+1, s+v, s2+v*v end
    end
  end
  mu[j] = n > 0 and s/n or 0
  sd[j] = n > 1 and math.sqrt(math.max(s2/n - mu[j]^2, 0)) + 1e-9 or 1
end
local function cell(r, j)
  local v = r[j]
  return type(v) == "number" and v or mu[j]
end

---------------------------------------------------------------- features for regression
local MAIN = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK   = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local function raw(r)
  local f, six = {}, {}
  for _, n in ipairs(MAIN) do local v = cell(r, at[n]); f[#f+1] = v; six[#six+1] = v end
  table.sort(six, function(a,b) return a > b end)
  f[#f+1] = six[1]
  f[#f+1] = (six[1]+six[2]+six[3])/3
  f[#f+1] = cell(r, at["Reactions"])
  f[#f+1] = cell(r, at["Composure"])
  f[#f+1] = cell(r, at["Ball Control"])
  local g = 0
  for _, n in ipairs(GK) do g = g + cell(r, at[n]) end
  f[#f+1] = g / #GK
  f[#f+1] = cell(r, at["Skill moves"])
  f[#f+1] = cell(r, at["Weak foot"])
  return f
end

local F, GF = {}, {}
for i, r in ipairs(rows)  do F[i]  = raw(r) end
for i, r in ipairs(grows) do GF[i] = raw(r) end
local D = #F[1]
local fmu, fsd = {}, {}
for d = 1, D do
  local n, s, s2 = 0, 0, 0
  for _, set in ipairs{F, GF} do
    for _, f in ipairs(set) do n, s, s2 = n+1, s+f[d], s2+f[d]^2 end end
  fmu[d] = s/n
  fsd[d] = math.sqrt(math.max(s2/n - fmu[d]^2, 0)) + 1e-9
end
local function stdz(f)
  local z = {}
  for d = 1, D do z[d] = (f[d] - fmu[d]) / fsd[d] end
  return z
end
for i = 1, #F  do F[i]  = stdz(F[i])  end
for i = 1, #GF do GF[i] = stdz(GF[i]) end

---------------------------------------------------------------- 1. choose whom to label (k-means on free columns)
local Z = {}
for i, r in ipairs(rows) do
  local z = {}
  for k, j in ipairs(free) do z[k] = (cell(r, j) - mu[j]) / sd[j] end
  Z[i] = z
end
local K = #free
local function d2(a, b)
  local s = 0
  for k = 1, K do local x = a[k]-b[k]; s = s + x*x end
  return s
end

local idx = {}
for i = 1, #rows do idx[i] = i end
local cent = {}
for c, i in ipairs(ezr.some(idx, BUDGET)) do cent[c] = ezr.copy(Z[i]) end
local assign = {}
for iter = 1, 10 do
  for i = 1, #Z do
    local best, bd = 1, math.huge
    for c = 1, #cent do
      local d = d2(Z[i], cent[c]); if d < bd then best, bd = c, d end end
    assign[i] = best
  end
  local sums, cnt = {}, {}
  for c = 1, #cent do sums[c], cnt[c] = {}, 0; for k = 1, K do sums[c][k] = 0 end end
  for i = 1, #Z do
    local c = assign[i]; cnt[c] = cnt[c] + 1
    for k = 1, K do sums[c][k] = sums[c][k] + Z[i][k] end
  end
  for c = 1, #cent do
    if cnt[c] > 0 then for k = 1, K do cent[c][k] = sums[c][k] / cnt[c] end end
  end
end

local chosen, taken = {}, {}
for c = 1, #cent do
  local best, bd = nil, math.huge
  for i = 1, #Z do
    if not taken[i] then
      local d = d2(Z[i], cent[c]); if d < bd then best, bd = i, d end end
  end
  if best and #chosen < BUDGET then taken[best] = true; chosen[#chosen+1] = best end
end

local Y = {}
for _, i in ipairs(chosen) do
  local got = oracle.label(i - 1)
  Y[i] = got["OVR+"]
end
print(("labelled %d players (spent=%d of %d)"):format(#chosen, oracle.spent(), BUDGET))

---------------------------------------------------------------- 2. models
local function solve(A, b, n)
  for c = 1, n do
    local p = c
    for r = c+1, n do if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c+1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, n do A[r][k] = A[r][k] - f*A[c][k] end
        b[r] = b[r] - f*b[c]
      end
    end
  end
  local x = {}
  for c = n, 1, -1 do
    local s = b[c]
    for k = c+1, n do s = s - A[c][k]*x[k] end
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[c] = s / piv
  end
  return x
end

local function ridge(train, lambda)
  local n, mx, my = #train, {}, 0
  for d = 1, D do mx[d] = 0 end
  for _, i in ipairs(train) do
    my = my + Y[i]
    for d = 1, D do mx[d] = mx[d] + F[i][d] end
  end
  my = my / n
  for d = 1, D do mx[d] = mx[d] / n end
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0
    for q = 1, D do A[p][q] = (p == q) and lambda or 0 end
  end
  for _, i in ipairs(train) do
    local x = {}
    for d = 1, D do x[d] = F[i][d] - mx[d] end
    local yy = Y[i] - my
    for p = 1, D do
      b[p] = b[p] + x[p]*yy
      for q = 1, D do A[p][q] = A[p][q] + x[p]*x[q] end
    end
  end
  local w = solve(A, b, D)
  return function(f)
    local s = my
    for d = 1, D do s = s + w[d]*(f[d] - mx[d]) end
    return s
  end
end

local function knn(train, k)
  return function(f)
    local t = {}
    for _, i in ipairs(train) do
      local s = 0
      for d = 1, D do local x = f[d]-F[i][d]; s = s + x*x end
      t[#t+1] = {s, i}
    end
    table.sort(t, function(a, b) return a[1] < b[1] end)
    local sw, sy = 0, 0
    for j = 1, math.min(k, #t) do
      local w = 1 / (math.sqrt(t[j][1]) + 1e-3)
      sw, sy = sw + w, sy + w*Y[t[j][2]]
    end
    return sy / sw
  end
end

local function loo(make)
  local err, preds = 0, {}
  for j, i in ipairs(chosen) do
    local train = {}
    for jj, ii in ipairs(chosen) do if jj ~= j then train[#train+1] = ii end end
    local p = make(train)(F[i])
    preds[j] = p
    err = err + math.abs(p - Y[i])
  end
  return err / #chosen, preds
end

local cands = {}
for _, lam in ipairs{0.1, 1, 3, 10, 30} do
  cands[#cands+1] = {name = "ridge(l=" .. lam .. ")",
                     make = function(tr) return ridge(tr, lam) end}
end
for _, k in ipairs{2, 3, 5} do
  cands[#cands+1] = {name = "knn(k=" .. k .. ")",
                     make = function(tr) return knn(tr, k) end}
end

print("\nleave-one-out mean absolute error on the labelled players:")
local bestR, bestK
for _, c in ipairs(cands) do
  c.mae, c.preds = loo(c.make)
  print(("  %-14s %6.3f"):format(c.name, c.mae))
  if c.name:find"^ridge" then
    if not bestR or c.mae < bestR.mae then bestR = c end
  else
    if not bestK or c.mae < bestK.mae then bestK = c end
  end
end

-- blend of best ridge and best kNN, weight chosen by LOO
local bestW, bestWmae = 1, bestR.mae
for _, w in ipairs{0.9, 0.8, 0.7, 0.6, 0.5} do
  local e = 0
  for j, i in ipairs(chosen) do
    e = e + math.abs(w*bestR.preds[j] + (1-w)*bestK.preds[j] - Y[i])
  end
  e = e / #chosen
  if e < bestWmae then bestW, bestWmae = w, e end
end
if bestK.mae < bestWmae then bestW, bestWmae = 0, bestK.mae end
print(("chosen: %.1f * %s + %.1f * %s   (LOO MAE %.3f)"):format(
  bestW, bestR.name, 1-bestW, bestK.name, bestWmae))

---------------------------------------------------------------- 3. guess
local fr, fk = bestR.make(chosen), bestK.make(chosen)
local guesses = {}
for i, f in ipairs(GF) do
  local g = bestW*fr(f) + (1-bestW)*fk(f)
  guesses[i] = math.floor(g*100 + 0.5) / 100
end

print("\nfirst 10 guesses:")
print(("%4s %5s %5s %5s %5s %5s %5s %7s"):format("row","PAC","SHO","PAS","DRI","DEF","PHY","OVR?"))
for i = 1, math.min(10, #grows) do
  local r = grows[i]
  print(("%4d %5s %5s %5s %5s %5s %5s %7.2f"):format(i-1,
    tostring(r[at.PAC]), tostring(r[at.SHO]), tostring(r[at.PAS]),
    tostring(r[at.DRI]), tostring(r[at.DEF]), tostring(r[at.PHY]), guesses[i]))
end
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for i, g in ipairs(guesses) do out[i] = ("%.2f"):format(g) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
