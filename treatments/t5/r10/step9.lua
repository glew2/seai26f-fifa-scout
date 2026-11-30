-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Free columns are enough here, so no labels are bought.
-- 1. Hard checks on each report cell:
--    - missing or garbled cells;
--    - Weak foot and Skill moves outside 1..5, or not whole numbers;
--    - stats below 1 or above 99;
--    - stats far outside the range seen in the pool;
--    - fractions in columns that are always whole numbers in the pool.
-- 2. Soft checks: player stats hang together. For example, PAC tracks
--    Acceleration and Sprint Speed. For each free column, fit a ridge
--    regression that predicts it from all the other free columns.
--    Keepers and outfield players get separate models, because a
--    keeper's face stats mirror his GK stats. The models learn from
--    the 1,000 pool players.
-- 3. Score each report. A residual is divided by a robust scale (MAD
--    of the pool residuals) to give a robust z. A report's score is
--    its worst robust z, plus a large penalty for each failed hard
--    check.
-- 4. The pool gives a baseline: the 99.5th percentile of pool scores
--    (never below 6). Reports above that line are suspects. The top
--    10 are listed, most suspicious first.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local SPATH  = "../../../data/suspect_reports.csv"
local LAMBDA = 2
local HARD   = 20
local MAXOUT = 10

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------
local function load(path)
  local src = ezr.csv(path)
  local header = src()
  local rows = {}
  for row in src do rows[#rows + 1] = row end
  return header, rows
end
local header, pool = load(PATH)
local _, reps      = load(SPATH)
print(("pool: %d players; reports to check: %d"):format(#pool, #reps))

local colAt, xs = {}, {}
for j, name in ipairs(header) do
  colAt[name] = j
  if not name:find"[+-]$" then xs[#xs + 1] = j end
end
local q = #xs

local function num(v) return type(v) == "number" end

-- keepers: most face stats mirror GK stats
local PAIRS = {{"PAC","GK Diving"}, {"SHO","GK Handling"}, {"PAS","GK Kicking"},
               {"DRI","GK Reflexes"}, {"PHY","GK Positioning"}}
local function isGK(r)
  local m = 0
  for _, pr in ipairs(PAIRS) do
    local a, b = r[colAt[pr[1]]], r[colAt[pr[2]]]
    if num(a) and num(b) and math.abs(a - b) < 1e-9 then m = m + 1 end
  end
  return m >= 3
end

-- pool column facts for the hard checks ---------------------------------
local lo, hi, whole = {}, {}, {}
for _, j in ipairs(xs) do
  lo[j], hi[j], whole[j] = math.huge, -math.huge, true
  for _, r in ipairs(pool) do
    local v = r[j]
    if num(v) then
      lo[j], hi[j] = math.min(lo[j], v), math.max(hi[j], v)
      if v % 1 ~= 0 then whole[j] = false end
    end
  end
end
local SMALL = {["Weak foot"] = true, ["Skill moves"] = true}

local function hardChecks(r)
  local issues = {}
  for _, j in ipairs(xs) do
    local nm, v = header[j], r[j]
    if not num(v) then
      issues[#issues + 1] = ("%s missing/garbled (%s)"):format(nm, tostring(v))
    elseif SMALL[nm] then
      if v < 1 or v > 5 or v % 1 ~= 0 then
        issues[#issues + 1] = ("%s = %s (must be 1..5)"):format(nm, tostring(v))
      end
    else
      if v < 1 or v > 99 then
        issues[#issues + 1] = ("%s = %s (outside 1..99)"):format(nm, tostring(v))
      elseif lo[j] < math.huge and
             (v < lo[j] - 10 or v > hi[j] + 10) then
        issues[#issues + 1] = ("%s = %s (pool range %s..%s)"):format(
          nm, tostring(v), tostring(lo[j]), tostring(hi[j]))
      elseif whole[j] and v % 1 ~= 0 then
        issues[#issues + 1] = ("%s = %s (pool always whole)"):format(nm, tostring(v))
      end
    end
  end
  return issues
end

-- linear algebra ------------------------------------------------------
local function solve(A, b, p)
  local M = {}
  for i = 1, p do
    M[i] = {}
    for j = 1, p do M[i][j] = A[i][j] end
    M[i][p + 1] = b[i]
  end
  for c = 1, p do
    local piv, best = c, math.abs(M[c][c])
    for r = c + 1, p do
      if math.abs(M[r][c]) > best then piv, best = r, math.abs(M[r][c]) end
    end
    M[c], M[piv] = M[piv], M[c]
    local pv = M[c][c]
    if math.abs(pv) < 1e-12 then pv = 1e-12 end
    for j = c, p + 1 do M[c][j] = M[c][j] / pv end
    for r = 1, p do
      if r ~= c then
        local f = M[r][c]
        if f ~= 0 then
          for j = c, p + 1 do M[r][j] = M[r][j] - f * M[c][j] end
        end
      end
    end
  end
  local x = {}
  for i = 1, p do x[i] = M[i][p + 1] end
  return x
end

local function median(t)
  local s = ezr.sorted(t)
  if #s == 0 then return 0 end
  return s[math.floor(#s / 2) + 1]
end

-- one consistency model per group ----------------------------------------
local function buildModel(rows, name)
  local mu, sd = {}, {}
  for k, j in ipairs(xs) do
    local n, s, s2 = 0, 0, 0
    for _, r in ipairs(rows) do
      local v = r[j]
      if num(v) then n = n + 1; s = s + v; s2 = s2 + v * v end
    end
    mu[k] = n > 0 and s / n or 0
    local var = n > 1 and (s2 - s * s / n) / (n - 1) or 1
    sd[k] = math.max(math.sqrt(math.max(var, 0)), 0.5)
  end
  local function zrow(r)
    local z = {}
    for k, j in ipairs(xs) do
      local v = r[j]
      if not num(v) then v = mu[k] end
      z[k] = (v - mu[k]) / sd[k]
    end
    return z
  end
  local Z = {}
  for i, r in ipairs(rows) do Z[i] = zrow(r) end
  local C = {}
  for a = 1, q do
    C[a] = {}
    for b = 1, q do C[a][b] = 0 end
  end
  for _, z in ipairs(Z) do
    for a = 1, q do
      local za, row = z[a], C[a]
      for b = 1, q do row[b] = row[b] + za * z[b] end
    end
  end
  local W, scale = {}, {}
  for t = 1, q do
    local others = {}
    for k = 1, q do if k ~= t then others[#others + 1] = k end end
    local A, b = {}, {}
    for a, ka in ipairs(others) do
      A[a] = {}
      for c, kc in ipairs(others) do A[a][c] = C[ka][kc] end
      A[a][a] = A[a][a] + LAMBDA
      b[a] = C[ka][t]
    end
    local w = solve(A, b, #others)
    local full = {}
    for a, ka in ipairs(others) do full[ka] = w[a] end
    full[t] = 0
    W[t] = full
    local res = {}
    for i, z in ipairs(Z) do
      local s = 0
      for k = 1, q do s = s + full[k] * z[k] end
      res[i] = math.abs(z[t] - s)
    end
    scale[t] = math.max(1.4826 * median(res), 0.05)
  end
  print(("  %-8s model: %4d players, %d columns"):format(name, #rows, q))
  -- score a row: worst robust z, plus where it happened
  return function(r)
    local z = zrow(r)
    local worst, wk, all = 0, 1, {}
    for t = 1, q do
      local s = 0
      local w = W[t]
      for k = 1, q do s = s + w[k] * z[k] end
      local rz = math.abs(z[t] - s) / scale[t]
      all[t] = rz
      if rz > worst then worst, wk = rz, t end
    end
    -- expected raw value of the worst column
    local s = 0
    for k = 1, q do s = s + W[wk][k] * z[k] end
    return worst, xs[wk], mu[wk] + s * sd[wk]
  end
end

local gkRows, ofRows = {}, {}
for _, r in ipairs(pool) do
  if isGK(r) then gkRows[#gkRows + 1] = r else ofRows[#ofRows + 1] = r end
end
print("\nconsistency models (each column predicted from the others):")
local scoreOF, scoreGK
if #gkRows >= 15 then
  scoreOF = buildModel(ofRows, "outfield")
  scoreGK = buildModel(gkRows, "keeper")
else
  scoreOF = buildModel(pool, "all")
  scoreGK = scoreOF
end

local function score(r)
  local gk = isGK(r)
  local s, j, expect = (gk and scoreGK or scoreOF)(r)
  local issues = hardChecks(r)
  return s + HARD * #issues, s, j, expect, issues, gk
end

-- baseline from the pool ---------------------------------------------
local base = {}
for i, r in ipairs(pool) do base[i] = (score(r)) end
local sb = ezr.sorted(base)
local line = math.max(6, sb[math.max(1, math.floor(0.995 * #sb))])
print(("\npool baseline: median score %.2f, 99.5th pct %.2f -> suspect line %.2f"):format(
  median(base), sb[math.max(1, math.floor(0.995 * #sb))], line))

-- score the reports --------------------------------------------------
local out = {}
for i, r in ipairs(reps) do
  local tot, soft, j, expect, issues, gk = score(r)
  out[#out + 1] = {id = i - 1, tot = tot, soft = soft, j = j,
                   expect = expect, issues = issues, gk = gk, row = r}
end
table.sort(out, function(a, b)
  if a.tot ~= b.tot then return a.tot > b.tot end
  return a.id < b.id end)

print("\nmost suspicious reports:")
print(("  %4s %7s %6s  %s"):format("row", "score", "type", "why"))
local suspects = {}
for k = 1, math.min(15, #out) do
  local o = out[k]
  local flag = o.tot > line and #suspects < MAXOUT
  if flag then suspects[#suspects + 1] = o.id end
  local why
  if #o.issues > 0 then
    why = table.concat(o.issues, "; ")
  else
    why = ("%s = %s, expected about %.0f (robust z %.1f)"):format(
      header[o.j], tostring(o.row[o.j]), o.expect, o.soft)
  end
  print(("%s %4d %7.1f %6s  %s"):format(flag and "*" or " ",
    o.id, o.tot, o.gk and "GK" or "out", why))
end
if #suspects == 0 then           -- nothing over the line: give the top few
  for k = 1, math.min(3, #out) do suspects[#suspects + 1] = out[k].id end
  print("\nno report clears the suspect line; listing the top 3 anyway")
end

print(("\nanswer: %d report(s) look like data entry errors (marked *)"):format(#suspects))
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for k, v in ipairs(suspects) do parts[k] = tostring(v) end
print('{"suspects": [' .. table.concat(parts, ", ") .. ']}')
