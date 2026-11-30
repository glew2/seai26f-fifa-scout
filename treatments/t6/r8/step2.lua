-- step2.lua: "Guess a player's overall rating from his stats"
-- Label 50 varied players, fit a small kernel ridge model (linear + nearness),
-- then guess OVR+ for the new players. Goalkeepers get their own model.
-- (step1.lua is a script with no functions to call, and requiring it would
-- spend the whole label budget, so this reuses ezr directly.)
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local new = ezr.Tbl(ezr.csv("../../../data/guess_reports.csv"))
tbl.model = oracle.model

local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local OVR = at["OVR+"]

-- A goalkeeper's headline stats repeat his GK stats.
local function keeper(r)
  return r[at.PAC] == r[at["GK Diving"]] and r[at.SHO] == r[at["GK Handling"]] end

local function kernel(g, a, b)
  local s = 0
  for _, c in ipairs(g.cols.x) do
    local u, v, sd = a[c.at], b[c.at], c:div() + 1e-32
    if u ~= "?" and v ~= "?" then
      s = s + (u - c.mu) / sd * (v - c.mu) / sd end end
  return s / #g.cols.x + math.exp(-(g:distx(a, b) / 0.3) ^ 2) end

-- Pick k varied rows: each next one is drawn with odds ~ squared distance.
local function varied(g, k)
  local out, near = { g.rows[ezr.rand(#g.rows)] }, {}
  while #out < k do
    local all = 0
    for j, r in ipairs(g.rows) do
      near[j] = math.min(near[j] or 1e9, g:distx(r, out[#out]) ^ 2)
      all = all + near[j] end
    local stop, j = ezr.rand() * all, 0
    repeat j = j + 1; stop = stop - near[j] until stop <= 0 or j == #g.rows
    ezr.push(out, g.rows[j]) end
  return out end

-- Ridge weights for the labelled rows, leaving out row number `skip`.
local function fit(K, y, lambda, skip)
  local use, mu = {}, 0
  for i = 1, #y do
    if i ~= skip then ezr.push(use, i); mu = mu + y[i] end end
  mu = mu / #use
  local A, w = {}, {}
  for i, p in ipairs(use) do
    A[i] = {}
    for j, q in ipairs(use) do A[i][j] = K[p][q] + (i == j and lambda or 0) end
    w[i] = y[p] - mu end
  for i = 1, #use do
    for j = i + 1, #use do
      local f = A[j][i] / A[i][i]
      for c = i, #use do A[j][c] = A[j][c] - f * A[i][c] end
      w[j] = w[j] - f * w[i] end end
  for i = #use, 1, -1 do
    for c = i + 1, #use do w[i] = w[i] - A[i][c] * w[c] end
    w[i] = w[i] / A[i][i] end
  return function(k) -- k[i] = kernel of the query with labelled row i
    local s = mu
    for i, p in ipairs(use) do s = s + w[i] * k[p] end
    return s end end

local function learn(g, n)
  local lab, y, K = varied(g, n), {}, {}
  for i, r in ipairs(lab) do g:label(r); y[i] = r[OVR] end
  for i, a in ipairs(lab) do
    K[i] = {}
    for j, b in ipairs(lab) do K[i][j] = kernel(g, a, b) end end
  local best = ezr.least()
  for _, lambda in ipairs{0.003, 0.01, 0.03, 0.1, 0.3, 1} do
    local err = 0
    for i = 1, n do err = err + math.abs(fit(K, y, lambda, i)(K[i]) - y[i]) end
    best{err / n, lambda} end
  local model = fit(K, y, best()[2])
  return function(row)
    local k = {}
    for i, r in ipairs(lab) do k[i] = kernel(g, row, r) end
    return model(k) end, best()[1] end

local groups = {[true] = {}, [false] = {}}
for _, r in ipairs(tbl.rows) do ezr.push(groups[keeper(r)], r) end

local nGK = math.max(6, math.floor(50 * #groups[true] / #tbl.rows + 0.5))
nGK = math.min(nGK, #groups[true])
local guess = {}
for _, kind in ipairs{false, true} do
  local n = kind and nGK or 50 - nGK
  n = math.min(n, #groups[kind])
  if n > 1 then
    local err
    guess[kind], err = learn(tbl:clone(groups[kind]), n)
    print(("%-11s labelled %2d, typical error (leave-one-out) %.2f OVR points")
          :format(kind and "Goalkeepers" or "Outfield", n, err)) end end
print(("Labels bought: %d of 50\n"):format(oracle.spent()))

local out = {}
print(" new  type      guessed OVR")
for j, r in ipairs(new.rows) do
  local kind = keeper(r)
  local v = (guess[kind] or guess[not kind])(r)
  v = math.max(1, math.min(99, v))
  out[j] = ("%.1f"):format(v)
  print(("%4d  %-9s %6.1f"):format(j - 1, kind and "keeper" or "outfield", v)) end

print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
