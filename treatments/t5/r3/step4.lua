-- step4.lua : "As new scouting reports come in one at a time, tell me right
--              away if each player is worth a closer look"
-- Strategy:
--   1) Spend the 50 labels on scout1000.csv. Players are spread across a
--      cheap quality proxy (the mean of the top-3 face stats). This covers
--      the whole range of ratings and ages that a regression needs.
--   2) Fit two ridge regressions on free-column features. One predicts
--      OVR+ and the other predicts Age-. Each lambda is picked by
--      leave-one-out error.
--   3) Score a player by d2h (distance to heaven) from his predicted goals.
--      High OVR and young age give a d2h near 0, which is best.
--   4) The reference set is the predicted d2h of all 1000 scout players.
--      Each stream report is read in file order and scored at once. It is
--      flagged if its d2h is in the best 20% of the reference players plus
--      the reports seen so far. No future reports are used.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local SPATH  = "../../../data/stream_reports.csv"
local BUDGET = 50
local TOPF   = 0.20

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local function load(path)
  local src = ezr.csv(path)
  local header = src()
  local rows = {}
  for r in src do rows[#rows+1] = r end
  return header, rows
end

local header, rows = load(PATH)
local at = {}
for j, name in ipairs(header) do at[name] = j end

local FACE = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local EXTRA = {"Reactions","Composure","Ball Control","Stamina",
               "Acceleration","Sprint Speed","Agility","Strength"}
local NEED = {}
for _, n in ipairs(FACE)  do NEED[#NEED+1] = n end
for _, n in ipairs(EXTRA) do NEED[#NEED+1] = n end

-- means come from scout1000 only. They fill in any "?" in a free column.
local colmean = {}
for _, name in ipairs(NEED) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    local v = r[at[name]]
    if type(v) == "number" then s, n = s + v, n + 1 end
  end
  colmean[name] = n > 0 and s / n or 0
end

local function get(r, a, name)
  local v = a[name] and r[a[name]]
  if type(v) ~= "number" then v = colmean[name] end
  return v
end

local function features(r, a)
  local f, face, s = {}, {}, 0
  for _, n in ipairs(FACE) do
    local v = get(r, a, n)
    face[#face+1] = v; f[#f+1] = v; s = s + v
  end
  table.sort(face, function(x, y) return x > y end)
  f[#f+1] = (face[1] + face[2] + face[3]) / 3
  f[#f+1] = face[1]
  f[#f+1] = s / 6
  for _, n in ipairs(EXTRA) do f[#f+1] = get(r, a, n) end
  return f
end

---------------------------------------------------------------- label
local order = {}
for i = 1, #rows do
  local f = features(rows[i], at)
  order[i] = { i = i - 1, proxy = f[7] }
end
table.sort(order, function(x, y)
  if x.proxy == y.proxy then return x.i < y.i end
  return x.proxy < y.proxy end)

local chosen, seen = {}, {}
for k = 0, BUDGET - 1 do
  local p = math.floor(k * (#order - 1) / (BUDGET - 1) + 0.5) + 1
  local i = order[p].i
  if not seen[i] then seen[i] = true; chosen[#chosen+1] = i end
end

local X, YO, YA = {}, {}, {}
for _, i in ipairs(chosen) do
  local g = oracle.label(i)
  X[#X+1]   = features(rows[i + 1], at)
  YO[#YO+1] = g["OVR+"]
  YA[#YA+1] = g["Age-"]
end
print(("labels spent: %d (all on scout1000.csv)"):format(oracle.spent()))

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

local function fit(Y, idxs, lambda)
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

local function best(Y, name)
  local bestL, bestE = 1, math.huge
  for _, L in ipairs({0.1, 0.3, 1, 3, 10, 30, 100}) do
    local err = 0
    for i = 1, #X do
      local idxs = {}
      for j = 1, #X do if j ~= i then idxs[#idxs+1] = j end end
      err = err + math.abs(fit(Y, idxs, L)(X[i]) - Y[i])
    end
    err = err / #X
    if err < bestE then bestL, bestE = L, err end
  end
  print(("%-5s ridge: lambda=%s  LOO MAE=%.2f"):format(name, tostring(bestL), bestE))
  local all = {}
  for i = 1, #X do all[i] = i end
  local f = fit(Y, all, bestL)
  local lo, hi = math.huge, -math.huge
  for _, y in ipairs(Y) do lo, hi = math.min(lo, y), math.max(hi, y) end
  return function(feat)
    return math.max(lo - 3, math.min(hi + 3, f(feat))) end
end

local predOVR = best(YO, "OVR+")
local predAge = best(YA, "Age-")

---------------------------------------------------------------- d2h scoring
local novr, nage = ezr.adds(YO), ezr.adds(YA)   -- normalizers from labels
local function d2h(ovr, age)
  local a = 1 - novr:norm(ovr)        -- heaven for OVR is 1
  local b = nage:norm(age)            -- heaven for Age is 0
  return math.sqrt((a*a + b*b) / 2) end

-- reference: predicted d2h of all 1000 scout players, kept sorted
local ref = {}
for _, r in ipairs(rows) do
  local f = features(r, at)
  ref[#ref+1] = d2h(predOVR(f), predAge(f))
end
table.sort(ref)

local function insert(t, v)
  local lo, hi = 1, #t + 1
  while lo < hi do
    local m = math.floor((lo + hi) / 2)
    if t[m] < v then lo = m + 1 else hi = m end
  end
  table.insert(t, lo, v)
end

---------------------------------------------------------------- stream
local src  = ezr.csv(SPATH)
local sh   = src()
local sat  = {}
for j, name in ipairs(sh) do sat[name] = j end

print(("\nflag rule: predicted d2h within best %d%% of everything seen so far")
      :format(TOPF * 100))
print(("%4s %6s %5s %6s %6s  %s"):format("row","OVR?","Age?","d2h","cut","decision"))

local flagged, n = {}, 0
for r in src do
  local row = n
  n = n + 1
  local f = features(r, sat)
  local o, a = predOVR(f), predAge(f)
  local s = d2h(o, a)
  insert(ref, s)                                   -- seen so far
  local cut = ref[math.max(1, math.floor(TOPF * #ref))]
  local yes = s <= cut
  if yes then flagged[#flagged+1] = row end
  print(("%4d %6.1f %5.1f %6.3f %6.3f  %s"):format(row, o, a, s, cut,
        yes and "CLOSER LOOK" or "-"))
end

print(("\nreports read: %d   flagged: %d"):format(n, #flagged))
local strs = {}
for _, p in ipairs(flagged) do strs[#strs+1] = tostring(p) end
print('{"flagged": [' .. table.concat(strs, ", ") .. ']}')
