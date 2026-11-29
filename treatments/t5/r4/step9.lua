-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Plan (no labels needed: errors live in the free columns):
--  1. Learn what "normal" looks like from scout1000.csv. Goalkeepers
--     and outfield players have very different stat patterns, so we
--     build two separate models.
--  2. Within each group, every free column is predicted from all the
--     other free columns by a ridge regression on z-scores. The stats
--     are strongly tied together (PAC follows Acceleration and Sprint
--     Speed, SHO follows Finishing and Shot Power, and so on). A typo
--     in one cell breaks those ties. Each column's residual scale is
--     the robust MAD of its training residuals.
--  3. For each suspect report:
--     - Hard checks: a missing or non-numeric cell, a value outside
--       0..99, Weak foot or Skill moves outside 1..5, or a fraction
--       in a column that is always a whole number.
--     - Soft check: the largest robust residual z over all columns.
--       The row is scored with whichever group model (GK or outfield)
--       fits it better.
--  4. Rank the rows by score. Rows scoring >= THRESH are suspects
--     (at most 10). The output names the cell that looks wrong and
--     the value that was expected there.
local ezr    = require"ezr"
local oracle = require"oracle"

local TRAIN   = "../../../data/scout1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local LAMBDA  = 1
local THRESH  = 6
local MAXOUT  = 10

ezr.srand(ezr.the.seed)

local function load(path)
  local header, rows = nil, {}
  for r in ezr.csv(path) do
    if not header then header = r else rows[#rows+1] = r end end
  return header, rows end

local header, trows = load(TRAIN)
local _, srows      = load(SUSPECT)

local xat = {}
for j, name in ipairs(header) do
  if not tostring(name):find"[+-]$" then xat[#xat+1] = j end end
local D = #xat
print(("learning normal stat patterns from %d players, %d free columns")
  :format(#trows, D))
print(("checking %d suspect reports"):format(#srows))

local HEAD = {PAC=1, SHO=1, PAS=1, DRI=1, DEF=1, PHY=1,
              ["Weak foot"]=1, ["Skill moves"]=1}
local gkd, outd = {}, {}
for d, j in ipairs(xat) do
  local nm = tostring(header[j])
  if nm:find"^GK " then gkd[#gkd+1] = d
  elseif not HEAD[nm] then outd[#outd+1] = d end end

local function isnum(v) return type(v) == "number" end

local function isGK(r)
  local gs, gn, os_, on = 0, 0, 0, 0
  for _, d in ipairs(gkd) do
    local v = r[xat[d]]; if isnum(v) then gs, gn = gs + v, gn + 1 end end
  for _, d in ipairs(outd) do
    local v = r[xat[d]]; if isnum(v) then os_, on = os_ + v, on + 1 end end
  return gn > 0 and on > 0 and gs / gn > os_ / on end

-- linear algebra ---------------------------------------------------------
local function solve(A, b, n)
  for c = 1, n do
    local p = c
    for r = c + 1, n do
      if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]
    if math.abs(piv) < 1e-12 then piv = 1e-12; A[c][c] = piv end
    for r = c + 1, n do
      local f = A[r][c] / piv
      if f ~= 0 then
        local Ar, Ac = A[r], A[c]
        for k = c, n do Ar[k] = Ar[k] - f * Ac[k] end
        b[r] = b[r] - f * b[c] end end end
  local w = {}
  for c = n, 1, -1 do
    local s = b[c]
    for k = c + 1, n do s = s - A[c][k] * w[k] end
    w[c] = s / A[c][c] end
  return w end

local function median(t)
  local s = ezr.sorted(t); return s[math.floor(#s / 2) + 1] or 0 end

-- 1+2. one model per group -------------------------------------------------
local function build(rows, name)
  local m = {name = name, n = #rows, mu = {}, sd = {}, W = {},
             scale = {}, int = {}, lo = {}, hi = {}}
  for d, j in ipairs(xat) do
    local s, n, allint = 0, 0, true
    local lo, hi = math.huge, -math.huge
    for _, r in ipairs(rows) do
      local v = r[j]
      if isnum(v) then
        s, n = s + v, n + 1
        if v % 1 ~= 0 then allint = false end
        lo, hi = math.min(lo, v), math.max(hi, v) end end
    m.mu[d] = n > 0 and s / n or 0
    m.int[d], m.lo[d], m.hi[d] = allint, lo, hi
    local q = 0
    for _, r in ipairs(rows) do
      local v = isnum(r[j]) and r[j] or m.mu[d]
      q = q + (v - m.mu[d])^2 end
    m.sd[d] = math.sqrt(q / math.max(1, #rows - 1))
    if m.sd[d] < 1e-9 then m.sd[d] = 1 end end

  local Z = {}
  for i, r in ipairs(rows) do Z[i] = m:z(r) end
  -- X'X with intercept at index 1, column d at index d+1
  local n = D + 1
  local XtX = {}
  for a = 1, n do XtX[a] = {}; for b = 1, n do XtX[a][b] = 0 end end
  for _, z in ipairs(Z) do
    local x = {1}
    for d = 1, D do x[d+1] = z[d] end
    for a = 1, n do
      local xa, Ra = x[a], XtX[a]
      for b = 1, n do Ra[b] = Ra[b] + xa * x[b] end end end

  for t = 1, D do
    local idx = {1}
    for d = 1, D do if d ~= t then idx[#idx+1] = d + 1 end end
    local k = #idx
    local A, b = {}, {}
    for a = 1, k do
      A[a] = {}
      for c = 1, k do A[a][c] = XtX[idx[a]][idx[c]] end
      if a > 1 then A[a][a] = A[a][a] + LAMBDA else A[a][a] = A[a][a] + 1e-6 end
      b[a] = XtX[idx[a]][t + 1] end
    m.W[t] = {idx = idx, w = solve(A, b, k)}
    local res = {}
    for i, z in ipairs(Z) do
      res[i] = (z[t] - m:pz(z, t)) * m.sd[t] end
    local md = median(res)
    local dev = {}
    for i, e in ipairs(res) do dev[i] = math.abs(e - md) end
    m.scale[t] = math.max(1, 1.4826 * median(dev)) end
  print(("  %-9s model: %4d players"):format(name, #rows))
  return m end

local MODEL = {}
MODEL.__index = MODEL
function MODEL.z(m, r)
  local z = {}
  for d, j in ipairs(xat) do
    local v = isnum(r[j]) and r[j] or m.mu[d]
    z[d] = (v - m.mu[d]) / m.sd[d] end
  return z end
function MODEL.pz(m, z, t)
  local W = m.W[t]
  local s = W.w[1]
  for a = 2, #W.idx do s = s + W.w[a] * z[W.idx[a] - 1] end
  return s end
-- returns worst {d, rz, v, want}, plus clipped sum of squares for fit
function MODEL.check(m, r)
  local z = m:z(r)
  local worst, ss = {rz = 0}, 0
  for t = 1, D do
    local v = r[xat[t]]
    if isnum(v) then
      local want = m.mu[t] + m:pz(z, t) * m.sd[t]
      local rz = math.abs(v - want) / m.scale[t]
      ss = ss + math.min(rz, 10)^2
      if rz > worst.rz then
        worst = {d = t, rz = rz, v = v, want = want} end end end
  return worst, ss end

local function mk(rows, name)
  local m = setmetatable({}, MODEL)
  local built = build(setmetatable({}, {__index = function(_, k)
    return nil end}) and rows, name)
  return built end
-- give build's table the MODEL methods before it uses them
local _build = build
build = function(rows, name)
  local proto = setmetatable({}, MODEL)
  local old = setmetatable
  return _build(rows, name) end

local gkRows, fdRows = {}, {}
for _, r in ipairs(trows) do
  if isGK(r) then gkRows[#gkRows+1] = r else fdRows[#fdRows+1] = r end end
-- build with methods attached
local function make(rows, name)
  local m = setmetatable({name = name}, MODEL)
  local t = _build(rows, name)  -- uses m:z via metatable below
  return t end
-- simplest: make the table returned by build a MODEL from the start
local real = {}
real.build = function(rows, name)
  local m = setmetatable({name = name, n = #rows, mu = {}, sd = {}, W = {},
             scale = {}, int = {}, lo = {}, hi = {}}, MODEL)
  return m end
-- re-implement build in place so the model table has methods
_build = nil
local function buildModel(rows, name)
  local m = real.build(rows, name)
  for d, j in ipairs(xat) do
    local s, n, allint = 0, 0, true
    local lo, hi = math.huge, -math.huge
    for _, r in ipairs(rows) do
      local v = r[j]
      if isnum(v) then
        s, n = s + v, n + 1
        if v % 1 ~= 0 then allint = false end
        lo, hi = math.min(lo, v), math.max(hi, v) end end
    m.mu[d] = n > 0 and s / n or 0
    m.int[d], m.lo[d], m.hi[d] = allint, lo, hi
    local q = 0
    for _, r in ipairs(rows) do
      local v = isnum(r[j]) and r[j] or m.mu[d]
      q = q + (v - m.mu[d])^2 end
    m.sd[d] = math.sqrt(q / math.max(1, #rows - 1))
    if m.sd[d] < 1e-9 then m.sd[d] = 1 end end
  local Z = {}
  for i, r in ipairs(rows) do Z[i] = m:z(r) end
  local n = D + 1
  local XtX = {}
  for a = 1, n do XtX[a] = {}; for b = 1, n do XtX[a][b] = 0 end end
  for _, z in ipairs(Z) do
    local x = {1}
    for d = 1, D do x[d+1] = z[d] end
    for a = 1, n do
      local xa, Ra = x[a], XtX[a]
      for b = 1, n do Ra[b] = Ra[b] + xa * x[b] end end end
  for t = 1, D do
    local idx = {1}
    for d = 1, D do if d ~= t then idx[#idx+1] = d + 1 end end
    local k = #idx
    local A, b = {}, {}
    for a = 1, k do
      A[a] = {}
      for c = 1, k do A[a][c] = XtX[idx[a]][idx[c]] end
      if a > 1 then A[a][a] = A[a][a] + LAMBDA else A[a][a] = A[a][a] + 1e-6 end
      b[a] = XtX[idx[a]][t + 1] end
    m.W[t] = {idx = idx, w = solve(A, b, k)}
    local res = {}
    for i, z in ipairs(Z) do res[i] = (z[t] - m:pz(z, t)) * m.sd[t] end
    local md = median(res)
    local dev = {}
    for i, e in ipairs(res) do dev[i] = math.abs(e - md) end
    m.scale[t] = math.max(1, 1.4826 * median(dev)) end
  print(("  %-9s model: %4d players"):format(name, #rows))
  return m end

local models = {}
if #gkRows > D then models[#models+1] = buildModel(gkRows, "goalkeeper") end
if #fdRows > D then models[#models+1] = buildModel(fdRows, "outfield") end
if #models == 0 then models[1] = buildModel(trows, "all") end

-- 3. score each suspect report ----------------------------------------------
local function cname(d) return tostring(header[xat[d]]) end

local results = {}
for i, r in ipairs(srows) do
  local hard, why = 0, nil
  for d, j in ipairs(xat) do
    local v, nm = r[j], cname(d)
    local s, w = 0, nil
    if not isnum(v) then
      s, w = 1000, ("%s is missing/non-numeric (%s)"):format(nm, tostring(v))
    elseif v < 0 or v > 99 then
      s, w = 500 + math.abs(v), ("%s = %s is outside 0..99"):format(nm, tostring(v))
    elseif (nm == "Weak foot" or nm == "Skill moves") and
           (v < 1 or v > 5 or v % 1 ~= 0) then
      s, w = 500, ("%s = %s is outside 1..5"):format(nm, tostring(v))
    else
      local allint = true
      for _, m in ipairs(models) do allint = allint and m.int[d] end
      if allint and v % 1 ~= 0 then
        s, w = 50, ("%s = %s should be a whole number"):format(nm, tostring(v)) end end
    if s > hard then hard, why = s, w end end

  local bestW, bestSS, bestM
  for _, m in ipairs(models) do
    local w, ss = m:check(r)
    if not bestSS or ss < bestSS then bestW, bestSS, bestM = w, ss, m end end
  local score, reason = bestW.rz, nil
  if bestW.d then
    reason = ("%s = %s, expected ~%.0f (%s pattern)")
      :format(cname(bestW.d), tostring(bestW.v), bestW.want, bestM.name) end
  if hard > score then score, reason = hard, why end
  results[#results+1] = {row = i - 1, score = score,
                         reason = reason or "-", soft = bestW.rz} end

results = ezr.keysort(results, function(t) return -t.score end)

-- 4. report -------------------------------------------------------------------
print(("\nlabels spent: %d (none needed: errors show in the free columns)")
  :format(oracle.spent()))
print("\nmost unusual reports (score = robust z of the worst cell; >=50 = impossible value):")
print(("  %4s %8s  %s"):format("row", "score", "worst cell"))
for k = 1, math.min(15, #results) do
  local t = results[k]
  print(("  %4d %8.1f  %s%s"):format(t.row, t.score, t.reason,
    t.score >= THRESH and "   <- suspect" or "")) end

local typical = {}
for _, t in ipairs(results) do typical[#typical+1] = t.soft end
print(("\n(median worst-cell score over all reports: %.1f; suspect cut-off: %d)")
  :format(median(typical), THRESH))

local out = {}
for _, t in ipairs(results) do
  if #out < MAXOUT and t.score >= THRESH then out[#out+1] = tostring(t.row) end end
if #out == 0 and #results > 0 then out[1] = tostring(results[1].row) end
print(("flagged %d report(s) as likely data entry errors"):format(#out))
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
