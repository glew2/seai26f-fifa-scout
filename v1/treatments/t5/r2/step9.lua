-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Check every report in suspect_reports.csv against the 1,000 known
-- players in fifa1000.csv. A typo usually leaves one cell that does not
-- fit the rest of the row. The script uses three checks:
--   (1) hard checks: wrong cell count, text where a number belongs,
--       values outside the possible domain (stats 0..99, weak foot and
--       skill moves 1..5, age 14..50), values far outside the range
--       seen in the reference data, and decimals in whole-number columns;
--   (2) global check: for every column, a ridge regression predicts it
--       from all the other columns. A large residual, in residual-sd
--       units, means the cell does not fit the rest of the row;
--   (3) local check: the 15 most similar reference players (each column's
--       gap is capped, so one bad cell cannot hide the row). A large gap
--       from their mean, in their sd units, means the cell is odd for
--       this type of player.
-- A cell is suspicious only if BOTH (2) and (3) find it odd. This
-- protects unusual but real players, such as keepers, whom a linear
-- model fits badly. Row score = worst cell score + hard-check penalties.
-- The threshold comes from the 99th percentile of the same score on
-- reference players, so about 1% of clean players would pass it.
local ezr = require"ezr"

local REF     = "../../../data/fifa1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local K       = 15      -- neighbours for the local check
local LAMBDA  = 0.01    -- ridge strength (fraction of n)
local NCAL    = 300     -- reference rows used to set the threshold
local MAXOUT  = 10

ezr.srand(ezr.the.seed)
local tbl   = ezr.Tbl(ezr.csv(REF))
local rows  = tbl.rows
local N     = #rows
local names = tbl.cols.names
local P     = #names
local cols  = tbl.cols.all

-- per-column summaries
local mu, sd, lo, hi, isint = {}, {}, {}, {}, {}
for j = 1, P do
  mu[j], sd[j] = cols[j].mu, cols[j]:div() + 1e-9
  lo[j], hi[j], isint[j] = math.huge, -math.huge, true
  for _, r in ipairs(rows) do
    local v = r[j]
    if type(v) == "number" then
      if v < lo[j] then lo[j] = v end
      if v > hi[j] then hi[j] = v end
      if v % 1 ~= 0 then isint[j] = false end end end end

local function domain(j)
  local n = names[j]
  if n == "Weak foot" or n == "Skill moves" then return 1, 5 end
  if n == "Age-" then return 14, 50 end
  return 0, 99 end

local function zrow(r)
  local z = {}
  for j = 1, P do
    local v = r[j]
    z[j] = type(v) == "number" and (v - mu[j]) / sd[j] or 0 end
  return z end

local Z = {}
for i, r in ipairs(rows) do Z[i] = zrow(r) end

-- Gaussian elimination with partial pivoting
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p = i
    for k = i + 1, n do
      if math.abs(A[k][i]) > math.abs(A[p][i]) then p = k end end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local f = A[k][i] / piv
      if f ~= 0 then
        for m = i, n do A[k][m] = A[k][m] - f * A[i][m] end
        b[k] = b[k] - f * b[i] end end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for m = i + 1, n do s = s - A[i][m] * x[m] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv end
  return x end

-- global check: one ridge regression per column (standardized data)
local C = {}
for j = 1, P do C[j] = {}; for m = 1, P do C[j][m] = 0 end end
for i = 1, N do
  local z = Z[i]
  for j = 1, P do
    local zj, Cj = z[j], C[j]
    for m = j, P do Cj[m] = Cj[m] + zj * z[m] end end end
for j = 1, P do for m = 1, j - 1 do C[j][m] = C[m][j] end end

local beta, rsd = {}, {}   -- beta[t][j] (0 for j == t), residual sd raw
for t = 1, P do
  local F = {}
  for j = 1, P do if j ~= t then F[#F + 1] = j end end
  local A, b = {}, {}
  for a, j in ipairs(F) do
    A[a] = {}
    for c, m in ipairs(F) do
      A[a][c] = C[j][m] + ((a == c) and LAMBDA * N or 0) end
    b[a] = C[j][t] end
  local w = solve(A, b)
  local bt = {}
  for j = 1, P do bt[j] = 0 end
  for a, j in ipairs(F) do bt[j] = w[a] end
  beta[t] = bt
  local ss = 0
  for i = 1, N do
    local p = 0
    for j = 1, P do p = p + bt[j] * Z[i][j] end
    local e = (Z[i][t] - p) * sd[t]
    ss = ss + e * e end
  rsd[t] = math.sqrt(ss / math.max(1, N - P)) + 1e-6 end

-- local check: capped distance, so one bad cell cannot dominate
local function neighbours(z, skip)
  local d = {}
  for i = 1, N do
    if i ~= skip then
      local zi, s = Z[i], 0
      for j = 1, P do
        local g = z[j] - zi[j]
        g = g * g
        if g > 1 then g = 1 end
        s = s + g end
      d[#d + 1] = {s, i} end end
  table.sort(d, function(a, b)
    if a[1] == b[1] then return a[2] < b[2] end
    return a[1] < b[1] end)
  local out = {}
  for k = 1, math.min(K, #d) do out[k] = d[k][2] end
  return out end

-- statistical score of a row; returns score, worst column, expected value
local function statScore(r, z, skip)
  local nb = neighbours(z, skip)
  local best, bestj, bestexp = 0, 1, mu[1]
  for t = 1, P do
    local v = r[t]
    if type(v) == "number" then
      local p, bt = 0, beta[t]
      for j = 1, P do p = p + bt[j] * z[j] end
      local zlin = math.abs((z[t] - p) * sd[t]) / rsd[t]
      local s = ezr.Num()
      for _, i in ipairs(nb) do s:add(rows[i][t]) end
      local scale = math.max(s:div(), 0.2 * sd[t], 1e-6)
      local zloc = math.abs(v - s.mu) / scale
      local sc = math.min(zlin, zloc)
      if sc > best then best, bestj, bestexp = sc, t, s.mu end end end
  return best, bestj, bestexp end

-- calibrate threshold on clean reference rows (leave-one-out neighbours)
local calIdx = {}
for i = 1, N do calIdx[i] = i end
calIdx = ezr.some(calIdx, NCAL)
local cal = {}
for _, i in ipairs(calIdx) do cal[#cal + 1] = (statScore(rows[i], Z[i], i)) end
table.sort(cal)
local threshold = math.max(4, cal[math.max(1, math.floor(#cal * 0.99))])

-- hard checks
local function hardChecks(r, notes)
  local pen = 0
  if #r ~= P then
    pen = pen + 100
    notes[#notes + 1] = ("has %d cells, expected %d"):format(#r, P) end
  for j = 1, P do
    local v = r[j]
    if v == nil then
      -- counted above
    elseif v == "?" then
      -- missing is not an entry error
    elseif type(v) ~= "number" then
      pen = pen + 100
      notes[#notes + 1] = ("%s is not a number (%s)"):format(names[j], tostring(v))
      r[j] = "?"
    else
      local dlo, dhi = domain(j)
      if v < dlo or v > dhi then
        pen = pen + 100
        notes[#notes + 1] = ("%s=%s impossible (%s..%s)"):format(
          names[j], ezr.show(v), dlo, dhi)
      elseif v < lo[j] - 0.5 * sd[j] or v > hi[j] + 0.5 * sd[j] then
        local gap = math.max(lo[j] - v, v - hi[j]) / sd[j]
        pen = pen + 20 + 10 * gap
        notes[#notes + 1] = ("%s=%s outside seen range %s..%s"):format(
          names[j], ezr.show(v), ezr.show(lo[j]), ezr.show(hi[j]))
      end
      if isint[j] and v % 1 ~= 0 then
        pen = pen + 20
        notes[#notes + 1] = ("%s=%s should be a whole number"):format(
          names[j], ezr.show(v)) end end end
  return pen end

-- score the reports
local src = ezr.csv(SUSPECT)
src()  -- skip header
local reports, id = {}, 0
for r in src do
  local notes = {}
  local pen = hardChecks(r, notes)
  local z = zrow(r)
  local s, j, ex = statScore(r, z, nil)
  reports[#reports + 1] = {id=id, score=s + pen, stat=s, pen=pen, col=j,
                           val=r[j], exp=ex, notes=notes}
  id = id + 1 end

local ranked = ezr.keysort(reports, function(x) return -x.score end)

print(("reference players: %d   reports checked: %d   columns: %d"):format(
  N, #reports, P))
print(("threshold: score > %.2f (99th pct of clean reference players)"):format(
  threshold))
print("")
print(("%4s %7s %6s %6s  %-20s %8s %8s  %s"):format(
  "row", "score", "stat", "rules", "odd cell", "value", "expect", "notes"))

local suspects = {}
for _, x in ipairs(ranked) do
  if x.score > threshold and #suspects < MAXOUT then
    suspects[#suspects + 1] = x.id
    print(("%4d %7.2f %6.2f %6.1f  %-20s %8s %8.1f  %s"):format(
      x.id, x.score, x.stat, x.pen, names[x.col], ezr.show(x.val), x.exp,
      table.concat(x.notes, "; "))) end end

local over = 0
for _, x in ipairs(reports) do if x.score > threshold then over = over + 1 end end
print("")
print(("reports over threshold: %d (showing up to %d, most suspicious first)"):format(
  over, MAXOUT))
print("Note: stat = worst cell's oddness (min of regression-residual z and")
print("      nearest-neighbour z); rules = penalty from hard checks;")
print("      expect = mean of that column among the most similar players.")

print('{"suspects": [' .. table.concat(suspects, ", ") .. ']}')
