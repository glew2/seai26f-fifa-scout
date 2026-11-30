-- step9.lua: "Spot a player whose stats look like a data entry error"
-- 1) Known players show how stats normally fit together. Goalkeepers and
--    outfield players are learned separately.
-- 2) Each stat is predicted from all the player's other stats (ridge
--    regression). A value far from its prediction is suspicious.
-- 3) Impossible values (out of range, not a number, fractions) are flagged too.
-- 4) The alarm bar comes from how surprising the known players look.
-- Only free columns are used, so no labels are bought.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA    = "../../../data/scout1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local LAMBDA  = 1
local FOLDS   = 5
local TOP     = 10

ezr.srand(ezr.the.seed)

local function read(file)
  local src = ezr.csv(file)
  local names, rows = src(), {}
  for r in src do
    local p = {}
    for j, n in ipairs(names) do p[n] = r[j] end
    rows[#rows + 1] = p
  end
  return names, rows
end

local names, old = read(DATA)
local _, new = read(SUSPECT)

local xs = {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then xs[#xs + 1] = n end
end
local N = #xs

local function isKeeper(p)
  local same = 0
  for _, q in ipairs{{"GK Diving", "PAC"}, {"GK Handling", "SHO"},
      {"GK Kicking", "PAS"}, {"GK Reflexes", "DRI"},
      {"GK Positioning", "PHY"}} do
    if p[q[1]] == p[q[2]] then same = same + 1 end
  end
  return same >= 3
end

local function limit(n)
  if n == "Weak foot" or n == "Skill moves" then return 1, 5 end
  return 1, 99
end

local function solve(A, b)
  local n = #b
  for c = 1, n do
    local Ac = A[c]
    for r = c + 1, n do
      local Ar = A[r]
      local f = Ar[c] / Ac[c]
      if f ~= 0 then
        for j = c, n do Ar[j] = Ar[j] - f * Ac[j] end
        b[r] = b[r] - f * b[c]
      end
    end
  end
  local x = {}
  for r = n, 1, -1 do
    local s = b[r]
    for j = r + 1, n do s = s - A[r][j] * x[j] end
    x[r] = s / A[r][r]
  end
  return x
end

-- for every stat, weights that predict it from all the other stats
local function fit(rows, skip)
  local D = N + 1
  local S = {}
  for i = 1, D do
    S[i] = {}
    for j = 1, D do S[i][j] = 0 end
  end
  for k, a in ipairs(rows) do
    if not (skip and skip(k)) then
      for i = 1, D do
        local Si, v = S[i], a[i]
        for j = 1, D do Si[j] = Si[j] + v * a[j] end
      end
    end
  end
  local W = {}
  for t = 2, D do
    local idx = {}
    for i = 1, D do
      if i ~= t then idx[#idx + 1] = i end
    end
    local A, b = {}, {}
    for r, i in ipairs(idx) do
      A[r] = {}
      for c, j in ipairs(idx) do
        A[r][c] = S[i][j] + ((r == c) and (i == 1 and 1e-8 or LAMBDA) or 0)
      end
      b[r] = S[i][t]
    end
    local x = solve(A, b)
    local w = {}
    for i = 1, D do w[i] = 0 end
    for r, i in ipairs(idx) do w[i] = x[r] end
    W[t - 1] = w
  end
  return W
end

local function predict(w, a)
  local s = 0
  for i = 1, N + 1 do s = s + w[i] * a[i] end
  return s
end

local function learn(rows)
  local g = {mu = {}, sd = {}, whole = {}, scale = {}}
  for j, n in ipairs(xs) do
    local s, whole, count = ezr.Num(n), 0, 0
    for _, p in ipairs(rows) do
      local v = p[n]
      if type(v) == "number" then
        s:add(v)
        count = count + 1
        if v % 1 == 0 then whole = whole + 1 end
      end
    end
    g.mu[j] = s.mu
    g.sd[j] = s:div() > 1e-9 and s:div() or 1
    g.whole[j] = count > 0 and whole / count > 0.99
  end
  function g.vector(p)
    local a = {1}
    for j, n in ipairs(xs) do
      local v = p[n]
      local lo, hi = limit(n)
      if type(v) ~= "number" or v < lo or v > hi then v = g.mu[j] end
      a[j + 1] = (v - g.mu[j]) / g.sd[j]
    end
    return a
  end
  local A = {}
  for k, p in ipairs(rows) do A[k] = g.vector(p) end
  g.W = fit(A)
  -- honest error sizes: predict players the weights have not seen
  local errs = {}
  for j = 1, N do errs[j] = {} end
  local folds = {}
  for f = 1, FOLDS do
    local W = fit(A, function(k) return k % FOLDS == f - 1 end)
    folds[f] = W
    for k, a in ipairs(A) do
      if k % FOLDS == f - 1 then
        for j = 1, N do
          errs[j][#errs[j] + 1] =
            math.abs(a[j + 1] - predict(W[j], a)) * g.sd[j]
        end
      end
    end
  end
  for j = 1, N do
    table.sort(errs[j])
    local q = errs[j][math.max(1, math.floor(0.95 * #errs[j]))] or 1
    g.scale[j] = math.max(1, q / 1.96)
  end
  g.folds, g.A = folds, A
  return g
end

-- how surprising is each cell of player p?
local function check(g, p, W)
  local a = g.vector(p)
  local cells = {}
  for j, n in ipairs(xs) do
    local v, lo, hi = p[n], limit(n)
    local want = g.mu[j] + g.sd[j] * predict(W[j], a)
    want = math.max(lo, math.min(hi, want))
    local z, why
    if type(v) ~= "number" then
      z, why = 20, "missing or not a number"
    elseif v < lo or v > hi then
      z, why = 100, "outside the possible range"
    else
      z = math.abs(v - want) / g.scale[j]
      why = "does not fit his other stats"
      if g.whole[j] and v % 1 ~= 0 then
        z, why = z + 20, "should be a whole number"
      end
    end
    cells[j] = {z = z, why = why, want = want, name = n, value = v, j = j}
  end
  return cells, a
end

local function total(cells)
  local one, two = 0, 0
  for _, c in ipairs(cells) do
    if c.z > one then one, two = c.z, one
    elseif c.z > two then two = c.z end
  end
  return one + 0.25 * math.max(0, two - 3)
end

-- which single cell, once corrected, explains the most surprise?
local function culprit(g, p, cells)
  local order = ezr.keysort(cells, function(c) return -c.z end)
  if order[1].z >= 20 then return order[1] end
  local best, who
  for _, c in ipairs(ezr.slice(order, 1, 12)) do
    local q = {}
    for k, v in pairs(p) do q[k] = v end
    q[c.name] = c.want
    local after = check(g, q, g.W)
    local s = 0
    for j, d in ipairs(after) do
      if j ~= c.j then s = s + math.min(400, d.z * d.z) end
    end
    if not best or s < best then best, who = s, c end
  end
  return who
end

local split = {[true] = {}, [false] = {}}
for _, p in ipairs(old) do
  local k = isKeeper(p)
  split[k][#split[k] + 1] = p
end
local models = {}
for _, k in ipairs{true, false} do
  if #split[k] > 0 then models[k] = learn(split[k]) end
end

-- the bar: only about 1 in 100 known players looks more surprising
local usual = {}
for kind, g in pairs(models) do
  for k, p in ipairs(split[kind]) do
    local cells = check(g, p, g.folds[k % FOLDS + 1])
    usual[#usual + 1] = total(cells)
  end
end
table.sort(usual)
local bar = usual[math.floor(0.99 * #usual)]

local found = {}
for k, p in ipairs(new) do
  local g = models[isKeeper(p)] or models[false]
  local cells = check(g, p, g.W)
  found[k] = {id = k - 1, p = p, g = g, cells = cells, score = total(cells)}
end
found = ezr.keysort(found, function(f) return -f.score end)

print("Which new reports look like they contain a data entry error?")
print(("Reports checked: %d, against %d known players (labels bought: %d)")
  :format(#new, #old, oracle.spent()))
print(("Alarm bar: surprise above %.1f (about 1 in 100 known players)")
  :format(bar))
print("")
print(("%4s %8s  %-18s %7s %8s  %s"):format(
  "row", "surprise", "suspect stat", "entered", "expected", "reason"))

local json = {}
for k = 1, math.min(TOP, #found) do
  local f = found[k]
  if f.score > bar then
    local c = culprit(f.g, f.p, f.cells)
    print(("%4d %8.1f  %-18s %7s %8.0f  %s"):format(
      f.id, f.score, c.name, tostring(c.value), c.want, c.why))
    json[#json + 1] = f.id
  end
end

if #json == 0 then print("No report stands out.") end
print("")
print("Most suspicious first. 'expected' is an estimate, not the true value.")
print("Caution: unusual players can look like errors, and small typos can")
print("slip through. Check each flagged report against its source.")
print('{"suspects": [' .. table.concat(json, ", ") .. ']}')
