-- step9.lua : "Spot a player whose stats look like a data entry error"
-- Plan (no labels needed: errors live in the FREE columns, so the oracle
--       budget is left untouched):
--   1. Learn from the 1,000 pool players how every free column depends on
--      the others. FIFA stats are tightly linked: PAC is built from
--      Acceleration + Sprint Speed, SHO from Finishing/Shot Power, etc.
--      Keepers and outfielders follow different patterns, so each group
--      gets its own models.
--   2. For every free column, fit a ridge regression on all the other free
--      columns, using standardized pool data. Measure each model's typical
--      error robustly (1.4826 * MAD of its pool residuals).
--   3. For each suspect report:
--        - hard checks: stats outside 1..99, Weak foot / Skill moves
--          outside 1..5, missing cells;
--        - soft check: robust z of (actual - predicted) for every column.
--      The row's suspicion = its worst column.
--   4. Calibrate: the same score on the pool shows what "normal" looks like.
--      The flag line is the larger of 5 and the pool's 99th percentile.
--   5. Report up to 10 rows above that line, most suspicious first.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local LAM     = 0.02    -- ridge penalty on the correlation scale
local MAXOUT  = 10

ezr.srand(ezr.the.seed)

-- 1. load ------------------------------------------------------------------
local function load(file)
  local names, rows = nil, {}
  for r in ezr.csv(file) do
    if not names then names = r else rows[#rows+1] = r end end
  return names, rows end

local names, pool = load(FILE)
local snames, sus = load(SUSPECT)
local N = #pool

local XN = {}
for _, s in ipairs(names) do
  if not s:find"[+-]$" then XN[#XN+1] = s end end
local D = #XN

local function index(hdr)
  local at = {}
  for j, s in ipairs(hdr) do at[s] = j end
  local pos = {}
  for d = 1, D do pos[d] = at[XN[d]] end
  return pos end
local PP, SP = index(names), index(snames)

local isGKcol, isSmall = {}, {}
for d = 1, D do
  isGKcol[d] = XN[d]:find"^GK " ~= nil
  isSmall[d] = (XN[d] == "Weak foot" or XN[d] == "Skill moves") end

-- raw values; "?" or junk -> nil (imputed later)
local function raw(r, pos)
  local x, miss = {}, {}
  for d = 1, D do
    local v = pos[d] and r[pos[d]]
    if type(v) == "number" then x[d] = v else x[d] = nil; miss[d] = true end end
  return x, miss end

local PV = {}
for i, r in ipairs(pool) do PV[i] = raw(r, PP) end

local gmean = {}
for d = 1, D do
  local s, n = 0, 0
  for i = 1, N do if PV[i][d] then s, n = s + PV[i][d], n + 1 end end
  gmean[d] = n > 0 and s / n or 0 end
for i = 1, N do
  for d = 1, D do if PV[i][d] == nil then PV[i][d] = gmean[d] end end end

local function isKeeper(x)
  local g, ng, o, no = 0, 0, 0, 0
  for d = 1, D do
    if isGKcol[d] then g, ng = g + x[d], ng + 1
    elseif not isSmall[d] then o, no = o + x[d], no + 1 end end
  if ng == 0 or no == 0 then return false end
  return g / ng > o / no + 10 end

print(("loaded %d pool players and %d suspect reports, %d free columns")
  :format(N, #sus, D))

-- 2. models per group ------------------------------------------------------
local function solve(A, b)
  local n = #b
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
    local piv = A[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c + 1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, n do A[r][k] = A[r][k] - f * A[c][k] end
        b[r] = b[r] - f * b[c] end end end
  local x = {}
  for r = n, 1, -1 do
    local s = b[r]
    for k = r + 1, n do s = s - A[r][k] * x[k] end
    local piv = A[r][r]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[r] = s / piv end
  return x end

local function median(t)
  local s = ezr.sorted(t)
  if #s == 0 then return 0 end
  local n = #s
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2 end

local function build(ids)
  local n = #ids
  local m, sd = {}, {}
  for d = 1, D do
    local s = 0
    for _, i in ipairs(ids) do s = s + PV[i][d] end
    m[d] = s / n
    local v = 0
    for _, i in ipairs(ids) do v = v + (PV[i][d] - m[d])^2 end
    sd[d] = math.max(0.5, math.sqrt(v / math.max(1, n - 1))) end
  local Zs = {}
  for k, i in ipairs(ids) do
    local z = {}
    for d = 1, D do z[d] = (PV[i][d] - m[d]) / sd[d] end
    Zs[k] = z end
  local C = {}
  for p = 1, D do C[p] = {} end
  for p = 1, D do
    for q = p, D do
      local s = 0
      for k = 1, n do s = s + Zs[k][p] * Zs[k][q] end
      s = s / math.max(1, n - 1)
      C[p][q], C[q][p] = s, s end end
  local W = {}
  for t = 1, D do
    local others = {}
    for d = 1, D do if d ~= t then others[#others+1] = d end end
    local A, b = {}, {}
    for a, p in ipairs(others) do
      A[a] = {}
      for c, q in ipairs(others) do
        A[a][c] = C[p][q] + (a == c and LAM or 0) end
      b[a] = C[p][t] end
    local w = solve(A, b)
    local wt = {}
    for a, p in ipairs(others) do wt[p] = w[a] end
    W[t] = wt end
  local model = {m = m, sd = sd, W = W, scale = {}}
  function model.predict(x, t)
    local s = 0
    for d, w in pairs(W[t]) do s = s + w * (x[d] - m[d]) / sd[d] end
    return m[t] + s * sd[t] end
  for t = 1, D do
    local res = {}
    for _, i in ipairs(ids) do res[#res+1] = PV[i][t] - model.predict(PV[i], t) end
    local md = median(res)
    local ad = {}
    for k, e in ipairs(res) do ad[k] = math.abs(e - md) end
    model.scale[t] = math.max(1, 1.4826 * median(ad)) end
  return model end

local gkIds, outIds = {}, {}
for i = 1, N do
  if isKeeper(PV[i]) then gkIds[#gkIds+1] = i else outIds[#outIds+1] = i end end
local mOut = build(outIds)
local mGK  = #gkIds >= 30 and build(gkIds) or mOut
print(("models fitted: %d outfielders, %d keepers"):format(#outIds, #gkIds))

-- 3. scoring ---------------------------------------------------------------
local function score(x, miss)
  local why, best = {}, nil
  local function offer(s, d, txt)
    why[#why+1] = {s = s, d = d, txt = txt}
    if not best or s > best.s then best = why[#why] end end
  local full = {}
  for d = 1, D do
    if x[d] == nil then full[d] = gmean[d]; offer(8, d, "missing value")
    else full[d] = x[d] end end
  for d = 1, D do
    local v = x[d]
    if v then
      if isSmall[d] then
        if v < 1 or v > 5 or v % 1 ~= 0 then
          offer(100 + math.abs(v - 3), d, "outside 1..5") end
      elseif v < 1 or v > 99 then
        offer(100 + math.max(1 - v, v - 99), d, "outside 1..99") end end end
  local model = isKeeper(full) and mGK or mOut
  for t = 1, D do
    local p = model.predict(full, t)
    local z = math.abs(full[t] - p) / model.scale[t]
    offer(z, t, ("expected ~%.0f"):format(p)) end
  return best.s, best, why end

local ps = {}
for i = 1, N do ps[i] = (score(PV[i], {})) end
table.sort(ps)
local P99 = ps[math.max(1, math.floor(0.99 * N))]
local LINE = math.max(5, P99)
print(("pool calibration: median worst-z %.2f, 99th pct %.2f -> flag line %.2f")
  :format(ps[math.floor(N / 2) + 1], P99, LINE))

local rows = {}
for j, r in ipairs(sus) do
  local x, miss = raw(r, SP)
  local s, b = score(x, miss)
  rows[#rows+1] = {row = j - 1, s = s, b = b, x = x} end
table.sort(rows, function(a, b)
  if a.s == b.s then return a.row < b.row end
  return a.s > b.s end)

-- 4. report ----------------------------------------------------------------
print("\nmost suspicious reports (score = robust z of worst column; >=100 = impossible value):")
print(("%5s %8s  %-20s %7s  %s"):format("row", "score", "column", "value", "note"))
for k = 1, math.min(15, #rows) do
  local r = rows[k]
  local v = r.x[r.b.d]
  print(("%5d %8.2f  %-20s %7s  %s%s"):format(r.row, r.s, XN[r.b.d],
    v and tostring(ezr.round(v)) or "?", r.b.txt,
    r.s >= LINE and "   <-- SUSPECT" or "")) end

local out = {}
for _, r in ipairs(rows) do
  if #out >= MAXOUT or r.s < LINE then break end
  out[#out+1] = tostring(r.row) end
if #out == 0 then out[1] = tostring(rows[1].row) end

print(("\n%d of %d reports flagged as likely data entry errors"):format(#out, #sus))
print(("labels spent: %d / 50 (errors sit in free columns, so none needed)")
  :format(oracle.spent()))
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
