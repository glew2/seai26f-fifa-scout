-- step9.lua: "Spot a player whose stats look like a data entry error"
-- A data entry error is a value that does not fit the rest of its row.
-- For each report, find its K nearest fifa1000 players (ezr's distx over
-- the x stats). Each cell is compared with the mean of those neighbours.
-- The gap is divided by the usual gap for that column. That usual gap is
-- calibrated on a sample of fifa1000 players, each against its own
-- neighbours. A row's suspicion is its worst cell. Rows are flagged when
-- they score above the 99th percentile of the calibration rows. Most
-- suspicious come first, up to 10. Non-numeric cells are maximally
-- suspicious, and distx treats them as "?".
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

local K, CAL = 5, 200

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

-- K nearest fifa1000 rows to r, ignoring the row `skip`
local function near(r, skip)
  local ds = {}
  for _, s in ipairs(tbl.rows) do
    if s ~= skip then ds[#ds + 1] = {tbl:distx(r, s), s} end end
  table.sort(ds, function(a, b) return a[1] < b[1] end)
  return ezr.slice(ds, 1, K) end

-- per column: |value - neighbour mean| and the neighbour mean
local function gaps(r, skip)
  local nn, out = near(r, skip), {}
  for _, c in ipairs(tbl.cols.all) do
    local m = 0
    for _, p in ipairs(nn) do m = m + p[2][c.at] / #nn end
    local v = r[c.at]
    out[c.at] = {type(v) == "number" and math.abs(v - m) or math.huge, m} end
  return out end

-- usual gap per column, from a sample of fifa1000 players
local cal, typ = {}, {}
for _, r in ipairs(ezr.some(tbl.rows, CAL)) do cal[#cal + 1] = gaps(r, r) end
for _, c in ipairs(tbl.cols.all) do
  typ[c.at] = math.max(1e-6, ezr.sum(cal, function(g) return g[c.at][1] end) / #cal) end

-- worst cell of a row, in units of that column's usual gap
local function worst(g)
  local b = {score = -1}
  for _, c in ipairs(tbl.cols.all) do
    local s = g[c.at][1] / typ[c.at]
    if s > b.score then b = {score = s, col = c, expect = g[c.at][2]} end end
  return b end

local calScores = ezr.sorted(ezr.map(cal, function(g) return worst(g).score end))
local cut = calScores[math.max(1, math.floor(0.99 * #calScores))]

-- score each suspect report
local found, src, first, n = {}, ezr.csv("../../../data/suspect_reports.csv"), true, 0
for r in src do
  if first then first = false else
    local clean = {}
    for j, v in ipairs(r) do clean[j] = type(v) == "number" and v or "?" end
    local w = worst(gaps(clean))
    w.id, w.value = n, r[w.col.at]
    found[#found + 1] = w
    n = n + 1 end end
found = ezr.keysort(found, function(w) return -w.score end)

print(("%-5s %7s  %-22s %9s %9s"):format("row", "score", "worst stat", "value", "expected"))
local picks = {}
for _, w in ipairs(ezr.slice(found, 1, 15)) do
  local hit = w.score > cut and #picks < 10
  if hit then picks[#picks + 1] = w.id end
  print(("%-5d %7.2f  %-22s %9s %9s %s"):format(w.id, w.score, w.col.name,
    ezr.show(w.value), ezr.show(w.expect), hit and "*" or "")) end
print(("%d reports read; cutoff (99th pct of normal players) %.2f; %d flagged"):format(
  n, cut, #picks))

print('{"suspects": [' .. table.concat(picks, ", ") .. ']}')
