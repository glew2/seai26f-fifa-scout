-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Earlier steps are scripts, not modules: requiring them would rerun them and
-- spend their budget. This needs no labels: errors live in the free columns.
-- Each report is scored two ways, using the 1000 known players as "normal":
--   1. out-of-range: how far each stat falls outside the min..max seen
--      (in units of that column's range), plus 1 for any non-numeric cell;
--   2. oddness: ezr's distx to its 5 nearest known players (a player
--      whose stat mix no real player shares).
-- Most suspicious = biggest out-of-range score, then oddness.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))

-- range of each free column over the known players
local lo, hi = {}, {}
for _, c in ipairs(tbl.cols.x) do
  lo[c.at], hi[c.at] = math.huge, -math.huge
  for _, r in ipairs(tbl.rows) do
    local v = r[c.at]
    if type(v) == "number" then
      lo[c.at], hi[c.at] = math.min(lo[c.at], v), math.max(hi[c.at], v) end end end

local reports, src = {}, ezr.csv("../../../data/suspect_reports.csv")
src() -- skip header
for r in src do reports[#reports+1] = r end

local scored = {}
for i, r in ipairs(reports) do
  local oob, why, worst = 0, "-", 0
  for _, c in ipairs(tbl.cols.x) do
    local v, bad = r[c.at], 0
    if type(v) ~= "number" then
      bad = (v == "?") and 0 or 1
    else
      bad = math.max(0, lo[c.at] - v, v - hi[c.at]) / (hi[c.at] - lo[c.at] + 1e-32) end
    oob = oob + bad
    if bad > worst then worst, why = bad, c.name .. "=" .. tostring(v) end end
  local ds = ezr.sorted(ezr.map(tbl.rows, function(s) return tbl:distx(r, s) end))
  local odd = ezr.adds(ezr.slice(ds, 1, 5)).mu
  scored[#scored+1] = {row=i-1, oob=oob, odd=odd, why=why} end

-- rank: out-of-range first, then oddness
local ranked = ezr.sorted(scored, function(a, b)
  if a.oob ~= b.oob then return a.oob > b.oob end
  return a.odd > b.odd end)

-- oddness cut-off: a report is odd if further from its neighbours than
-- 95% of known players are from theirs (leave-one-out, on a sample)
local base = {}
for _, r in ipairs(ezr.some(tbl.rows, 200)) do
  local ds = ezr.sorted(ezr.map(tbl.rows, function(s) return tbl:distx(r, s) end))
  base[#base+1] = ezr.adds(ezr.slice(ds, 2, 6)).mu end
base = ezr.sorted(base)
local cut = base[math.floor(0.95 * #base)]

print(("labels spent: %d   (oddness cut-off %.3f)"):format(oracle.spent(), cut))
print(" row  out-of-range  oddness  worst cell")
local out = {}
for _, s in ipairs(ranked) do
  if #out < 10 and (s.oob > 0 or s.odd > cut) then
    out[#out+1] = s.row
    print(("%4d %13.2f %8.3f  %s"):format(s.row, s.oob, s.odd, s.why)) end end
print(("%d suspect reports of %d"):format(#out, #reports))
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
