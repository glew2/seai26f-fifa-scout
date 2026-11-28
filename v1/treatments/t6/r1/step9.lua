-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Earlier steps are scripts, not modules, so requiring them would rerun them.
-- This step reuses the same ezr calls they use: Tbl, csv, column mid/div,
-- distx, keysort.
-- A report is suspect when either test fires:
--  1. Wild value. Some cell sits more than 4 sd from that column's mean
--     in fifa1000.csv. This catches typos like 750 for 75, or a negative.
--  2. Odd mix. No real player looks like it: the report's distance to its
--     nearest fifa1000 player (ezr's distx) is beyond the 99th percentile
--     of the same distance among the real players. This catches values
--     that are each plausible but do not fit together.
-- score = max(maxz/4, nn/q99), and a report with score > 1 is suspect.
-- The most suspicious report comes first.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ZMAX, Q = 4, 0.99

-- distance to the nearest row in tbl, skipping the row itself
local function nn(r)
  local lo = math.huge
  for _, s in ipairs(tbl.rows) do
    if s ~= r then lo = math.min(lo, tbl:distx(r, s)) end end
  return lo end

-- what "normal" nearest-neighbour distance looks like (on a sample, for speed)
local ref = ezr.sorted(ezr.map(ezr.some(tbl.rows, 200), nn))
local q99 = ref[math.max(1, math.floor(Q * #ref))]

-- the worst cell: the one furthest from its column mean, in sd units
local function wild(r)
  local z, col = 0, nil
  for _, c in ipairs(tbl.cols.all) do
    local v = r[c.at]
    if v ~= "?" then
      local d = math.abs(v - c:mid()) / (c:div() + 1e-32)
      if d > z then z, col = d, c end end end
  return z, col end

local src, all, j = ezr.csv("../../../data/suspect_reports.csv"), {}, -1
src() -- skip header
for r in src do
  j = j + 1
  local z, col = wild(r)
  local d = nn(r)
  ezr.push(all, {row=j, r=r, z=z, col=col, nn=d,
                 score=math.max(z / ZMAX, d / q99)}) end

local sus = {}
for _, s in ipairs(ezr.keysort(all, function(s) return -s.score end)) do
  if s.score > 1 and #sus < 10 then ezr.push(sus, s) end end

print(("reference: 99th pct nearest-neighbour distance = %.3f"):format(q99))
print(("%5s %6s %6s %6s  %-20s %8s %8s"):format(
      "row", "score", "maxz", "nn", "worst stat", "value", "mean"))
for _, s in ipairs(sus) do
  print(("%5d %6.2f %6.2f %6.3f  %-20s %8s %8s"):format(s.row, s.score, s.z,
        s.nn, s.col and s.col.name or "-",
        s.col and ezr.show(s.r[s.col.at]) or "-",
        s.col and ezr.show(s.col:mid()) or "-")) end
print(("%d of %d reports look suspect (showing up to 10)"):format(
      #sus, #all))

print('{"suspects": [' .. table.concat(ezr.map(sus, "row" and
      function(s) return s.row end), ", ") .. ']}')
