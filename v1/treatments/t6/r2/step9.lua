-- step9.lua: "Spot a player whose stats look like a data entry error"
-- A typo breaks the link between a stat and the rest of the player.
-- For each report, find its K nearest players in fifa1000.csv (ezr's
-- distx, over all stats). For every column, see how far the report's
-- value sits from those look-alikes' mean, in units of the usual gap
-- for that column (calibrated on a sample of fifa1000 players). The
-- worst column is the report's suspicion score. Reports scoring above
-- what genuine players reach (99th percentile) are suspects.
-- (Earlier steps are scripts, not modules, so only ezr is required.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local K   = 10

-- K look-alike players from fifa1000 (never the row itself)
local function nbrs(r)
  return ezr.slice(ezr.keysort(tbl.rows, function(z)
    return z == r and math.huge or tbl:distx(r, z) end), 1, K) end

-- report value minus look-alikes' mean, per column
local function gaps(r,    nb, out)
  nb, out = nbrs(r), {}
  for _, c in ipairs(tbl.cols.all) do
    out[c.at] = r[c.at] - ezr.adds(ezr.map(nb, c.at)):mid() end
  return out end

-- usual gap per column, from a sample of genuine players
ezr.srand(ezr.the.seed)
local sample, usual, calib = ezr.some(tbl.rows, 200), {}, {}
for _, c in ipairs(tbl.cols.all) do usual[c.at] = ezr.Num() end
for _, r in ipairs(sample) do
  local g = gaps(r)
  ezr.push(calib, g)
  for _, c in ipairs(tbl.cols.all) do usual[c.at]:add(g[c.at]) end end

-- suspicion: worst column gap in usual-gap units
local function score(g,    best)
  best = {z = -1}
  for _, c in ipairs(tbl.cols.all) do
    local z = math.abs(g[c.at]) / (usual[c.at]:div() + 1e-9)
    if z > best.z then best = {z = z, c = c, gap = g[c.at]} end end
  return best end

local ok = ezr.sorted(ezr.map(calib, function(g) return score(g).z end))
local cut = ok[math.floor(0.99 * #ok)]
print(("Genuine players: 99%% score below %.2f (max %.2f)"):format(
  cut, ok[#ok]))

-- score the reports
local src, all, n = ezr.csv("../../../data/suspect_reports.csv"), {}, 0
src()                                    -- skip header
for r in src do
  local s = score(gaps(r))
  s.row, s.v = n, r[s.c.at]
  ezr.push(all, s)
  n = n + 1 end
all = ezr.keysort(all, function(s) return -s.z end)

print(("Reports: %d"):format(n))
print(("%4s %6s  %-20s %8s %9s %s"):format(
  "row", "score", "odd stat", "value", "expected", "suspect"))
local picks = {}
for k, s in ipairs(all) do
  local bad = s.z > cut and #picks < 10
  if bad then ezr.push(picks, s.row) end
  if k <= 15 then
    print(("%4d %6.2f  %-20s %8s %9s %s"):format(
      s.row, s.z, s.c.name, ezr.show(s.v), ezr.show(s.v - s.gap),
      bad and "YES" or "")) end end

print('{"suspects": [' .. table.concat(picks, ", ") .. ']}')
