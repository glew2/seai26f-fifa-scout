-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Each report in suspect_reports.csv is checked against the 1000 reference
-- players in fifa1000.csv. A cell looks like a typo when it fails one of three
-- checks:
--   (1) impossible: not a number, or outside the scale (stats 1..99, stars
--       1..5, age 15..50);
--   (2) out of range: beyond anything seen in the reference pool;
--   (3) inconsistent: far from what the player's OTHER stats predict. For
--       every column we fit a ridge model on the reference players that
--       predicts it from all other columns. The cell score is the size of the
--       miss, in units of that model's usual error on the reference players.
-- A row's suspicion is its worst cell. The threshold comes from the reference
-- players themselves: a report must look stranger than 99% of them.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE    = "../../../data/fifa1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
ezr.srand(ezr.the.seed)

local floor, abs, sqrt, max, min = math.floor, math.abs, math.sqrt, math.max, math.min
local LAMBDA = 1     -- ridge penalty
local MAXOUT = 10    -- most suspects reported
local IMPOSSIBLE = 100

local t = ezr.Tbl(ezr.csv(FILE))
local function num(v) return type(v) == "number" end

local cols = t.cols.all
local C = #cols

-- per-column reference stats
local mu, sd, lo, hi = {}, {}, {}, {}
for j, c in ipairs(cols) do
  mu[j] = c.mu; sd[j] = c:div() + 1e-32
  lo[j], hi[j] = math.huge, -math.huge
  for _, r in ipairs(t.rows) do
    local v = r[c.at]
    if num(v) then lo[j] = min(lo[j], v); hi[j] = max(hi[j], v) end end end

-- plausible scale for each column
local function scale(name)
  if name == "Weak foot" or name == "Skill moves" then return 1, 5 end
  if name == "Age-" then return 15, 50 end
  return 1, 99 end

local function zrow(r)
  local z = {}
  for j, c in ipairs(cols) do
    local v = r[c.at]
    z[j] = num(v) and (v - mu[j]) / sd[j] or 0 end
  return z end

-- Gram matrix of standardized reference data
local G = {}
for i = 1, C do G[i] = {}; for j = 1, C do G[i][j] = 0 end end
local refZ = {}
for k, r in ipairs(t.rows) do
  local z = zrow(r); refZ[k] = z
  for i = 1, C do
    local zi, Gi = z[i], G[i]
    for j = i, C do Gi[j] = Gi[j] + zi * z[j] end end end
for i = 1, C do for j = 1, i - 1 do G[i][j] = G[j][i] end end

local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p = i
    for k = i + 1, n do if abs(A[k][i]) > abs(A[p][i]) then p = k end end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]; if abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local f = A[k][i] / piv
      if f ~= 0 then
        for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
        b[k] = b[k] - f * b[i] end end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    local piv = A[i][i]; if abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv end
  return x end

-- one ridge model per column: predict column j from all the others
local W = {}   -- W[j] = list of {k, weight}
for j = 1, C do
  local idx = {}
  for k = 1, C do if k ~= j then idx[#idx + 1] = k end end
  local A, b = {}, {}
  for a, ka in ipairs(idx) do
    A[a] = {}
    for bb, kb in ipairs(idx) do A[a][bb] = G[ka][kb] end
    A[a][a] = A[a][a] + LAMBDA
    b[a] = G[ka][j] end
  local w = solve(A, b)
  W[j] = {}
  for a, ka in ipairs(idx) do W[j][a] = {ka, w[a]} end end

local function predZ(z, j)
  local s = 0
  for _, p in ipairs(W[j]) do s = s + p[2] * z[p[1]] end
  return s end

-- residual spread per column on the reference players
local rsd = {}
for j = 1, C do
  local n = ezr.Num()
  for _, z in ipairs(refZ) do n:add(z[j] - predZ(z, j)) end
  rsd[j] = n:div() + 1e-6 end

-- score every cell of a row; return the row's cells sorted worst first
local function judge(r)
  local z = zrow(r)
  local cells = {}
  for j, c in ipairs(cols) do
    local v = r[c.at]
    local p = mu[j] + predZ(z, j) * sd[j]
    local s, why
    local a, b = scale(c.name)
    if not num(v) then s, why = IMPOSSIBLE, "not a number"
    elseif v < a or v > b then
      s, why = IMPOSSIBLE + abs(v - p) / sd[j], ("outside %d..%d"):format(a, b)
    else
      s = abs(z[j] - predZ(z, j)) / rsd[j]
      why = "inconsistent with other stats"
      local ex = max(lo[j] - v, v - hi[j], 0)
      if ex > 0 then
        s = max(s, 6 + ex / sd[j])
        why = ("beyond reference range %s..%s"):format(
          ezr.show(lo[j]), ezr.show(hi[j])) end end
    cells[#cells + 1] = {j = j, s = s, v = v, p = p, why = why} end
  return ezr.keysort(cells, function(x) return -x.s end) end

-- threshold from the reference pool
local refScores = {}
for _, r in ipairs(t.rows) do refScores[#refScores + 1] = judge(r)[1].s end
table.sort(refScores)
local P99 = refScores[floor(0.99 * #refScores)]
local THRESH = max(5, P99)

-- read the suspect reports
local src = ezr.csv(SUSPECT)
src() -- header
local reports = {}
for r in src do reports[#reports + 1] = r end

local judged = {}
for k, r in ipairs(reports) do
  local cells = judge(r)
  judged[#judged + 1] = {row = k - 1, r = r, cells = cells,
                         s = cells[1].s, s2 = cells[2] and cells[2].s or 0} end
judged = ezr.keysort(judged, function(x) return -(x.s + x.s2 / 1000) end)

print(("reference players: %d   columns: %d   reports checked: %d"):format(
  #t.rows, C, #reports))
print(("cell score = miss / usual model error (reference 99th pct of row max: %.2f)")
  :format(P99))
print(("a report is suspect when its worst cell scores above %.2f"):format(THRESH))
print("")
print(("%5s %7s  %-20s %8s %9s  %s"):format(
  "row", "score", "worst column", "value", "expected", "why"))

local suspects = {}
for _, x in ipairs(judged) do
  if x.s > THRESH and #suspects < MAXOUT then
    suspects[#suspects + 1] = x.row
    local c = x.cells[1]
    print(("%5d %7.2f  %-20s %8s %9.1f  %s"):format(
      x.row, x.s, cols[c.j].name, tostring(c.v), c.p, c.why))
    local c2 = x.cells[2]
    if c2 and c2.s > THRESH then
      print(("%5s %7.2f  %-20s %8s %9.1f  %s (may be knock-on)"):format(
        "", c2.s, cols[c2.j].name, tostring(c2.v), c2.p, c2.why)) end end end

if #suspects == 0 then print("  (no report looks like a data entry error)") end

print("")
print("Least suspicious reports, for contrast:")
for k = #judged, max(1, #judged - 2), -1 do
  local x = judged[k]
  print(("%5d %7.2f  %-20s"):format(x.row, x.s, cols[x.cells[1].j].name)) end

print("")
print(("suspects: %d of %d reports. Check the listed cell first; a typo in one")
  :format(#suspects, #reports))
print("stat can also make its neighbours look slightly off.")

local parts = {}
for k, v in ipairs(suspects) do parts[k] = tostring(v) end
print('{"suspects": [' .. table.concat(parts, ", ") .. ']}')
