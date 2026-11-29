-- step7.lua : "Show me the best trade-offs between how good a player is
--              and how young he is"
-- Strategy:
--   1) The best trade-offs are the Pareto front over (OVR+ up, Age- down).
--      A player is on the front if no other player is at least as good
--      AND at least as young, and strictly better on one of the two.
--   2) Labels are spent in stages:
--        a) 30 labels spread evenly over a free quality proxy (the mean
--           of the top-3 face stats). This covers weak and strong players.
--        b) Two ridge regressions (OVR+ and Age-) are fitted on the free
--           columns. All unlabelled players are then sorted into predicted
--           Pareto layers. Labels go first to the predicted front, spread
--           along it. This is done in two rounds of 10, with a refit in
--           between.
--   3) The true front is computed over all 50 labelled players and shown
--      from the highest rated to the youngest. A text plot of the
--      labelled players marks the front.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local BUDGET  = 50
local STAGE_A = 30
local ROUND   = 10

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

---------------------------------------------------------------- pareto
-- a dominates b: at least as good and as young, strictly better on one
local function dominates(a, b)
  return a.ovr >= b.ovr and a.age <= b.age and
         (a.ovr > b.ovr or a.age < b.age)
end

-- first nondominated layer of pts
local function front(pts)
  local out = {}
  for _, p in ipairs(pts) do
    local dom = false
    for _, q in ipairs(pts) do
      if q ~= p and dominates(q, p) then dom = true; break end
    end
    if not dom then out[#out+1] = p end
  end
  table.sort(out, function(a, b)
    if a.ovr ~= b.ovr then return a.ovr > b.ovr end
    if a.age ~= b.age then return a.age < b.age end
    return a.i < b.i end)
  return out
end

---------------------------------------------------------------- stage A
local lab, seen = {}, {}
local function buy(i)            -- i is a 0-based row number
  if seen[i] or oracle.spent() >= BUDGET then return end
  seen[i] = true
  local g = oracle.label(i)
  lab[#lab+1] = {i = i, ovr = g["OVR+"], age = g["Age-"]}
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

---------------------------------------------------------------- stage B
local function models()
  local X, YO, YA = {}, {}, {}
  for _, p in ipairs(lab) do
    X[#X+1] = FEAT[p.i + 1]; YO[#YO+1] = p.ovr; YA[#YA+1] = p.age
  end
  return bestRidge(X, YO, "OVR+"), bestRidge(X, YA, "Age-")
end

local round = 0
while oracle.spent() < BUDGET do
  round = round + 1
  print(("surrogate models, round %d:"):format(round))
  local pO, pA = models()
  local pool = {}
  for i = 1, #rows do
    if not seen[i-1] then
      pool[#pool+1] = {i = i - 1, ovr = pO(FEAT[i]), age = pA(FEAT[i])}
    end
  end
  local want = math.min(ROUND, BUDGET - oracle.spent())
  local picked = 0
  while picked < want and #pool > 0 do
    local layer = front(pool)
    local need = want - picked
    local take = {}
    if #layer <= need then take = layer
    else -- spread evenly along the predicted front
      local used = {}
      for k = 0, need - 1 do
        local pos = need == 1 and 1 or
          math.floor(k * (#layer - 1) / (need - 1) + 0.5) + 1
        if not used[pos] then used[pos] = true; take[#take+1] = layer[pos] end
      end
    end
    local gone = {}
    for _, p in ipairs(take) do buy(p.i); picked = picked + 1; gone[p] = true end
    for _, p in ipairs(layer) do gone[p] = true end
    local rest = {}
    for _, p in ipairs(pool) do if not gone[p] then rest[#rest+1] = p end end
    pool = rest
  end
  print(("  labels spent now %d (predicted front first)"):format(oracle.spent()))
  if picked == 0 then break end
end

---------------------------------------------------------------- answer
local best = front(lab)
local onFront = {}
for _, p in ipairs(best) do onFront[p] = true end

print(("\nBest trade-offs among %d labelled players (Pareto front, n=%d):")
      :format(#lab, #best))
print("no one else is both higher rated AND younger than these players")
print(("%4s %6s %5s %5s"):format("#", "row", "OVR", "Age"))
for j, p in ipairs(best) do
  print(("%4d %6d %5s %5s"):format(j, p.i, ezr.show(p.ovr), ezr.show(p.age)))
end

-- text plot: x = age, y = OVR; * = front, o = other labelled
local alo, ahi, olo, ohi = math.huge, -math.huge, math.huge, -math.huge
for _, p in ipairs(lab) do
  alo, ahi = math.min(alo, p.age), math.max(ahi, p.age)
  olo, ohi = math.min(olo, p.ovr), math.max(ohi, p.ovr)
end
local W, H = 40, 14
local grid = {}
for y = 1, H do grid[y] = {}; for x = 1, W do grid[y][x] = " " end end
for _, p in ipairs(lab) do
  local x = 1 + math.floor((p.age - alo) / math.max(1e-9, ahi - alo) * (W - 1) + 0.5)
  local y = 1 + math.floor((ohi - p.ovr) / math.max(1e-9, ohi - olo) * (H - 1) + 0.5)
  if onFront[p] then grid[y][x] = "*"
  elseif grid[y][x] ~= "*" then grid[y][x] = "o" end
end
print(("\nOVR (%s top .. %s bottom) vs Age (%s left .. %s right); * = front")
      :format(ezr.show(ohi), ezr.show(olo), ezr.show(alo), ezr.show(ahi)))
for y = 1, H do print("  |" .. table.concat(grid[y])) end
print("  +" .. string.rep("-", W))
print("(Caveat: front found from 50 labelled players, chosen to probe likely trade-offs.)")

local strs = {}
for _, p in ipairs(best) do strs[#strs+1] = tostring(p.i) end
print('{"front": [' .. table.concat(strs, ", ") .. ']}')
