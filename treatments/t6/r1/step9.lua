-- step9.lua: "Spot a player whose stats look like a data entry error"
-- No labels are needed (0 of the 50-label budget is spent): errors
-- show up in the free columns. Each report is judged against the 1000
-- scout1000 players, read into an ezr Tbl as in the earlier steps:
--   (a) a cell outside the pool's [min,max] for that stat is suspect;
--   (b) a cell far from the mean of the report's 5 nearest pool players
--       (ezr distx) is suspect, measured in that stat's pool sd units.
-- A report's score is its worst cell. The highest scores are the suspects.
-- (Earlier steps are scripts that spend budget when run, so we reuse ezr
-- directly in the same style instead of requiring them.)
local ezr = require"ezr"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)

-- pool range of each free stat
local lo, hi = {}, {}
for _, c in ipairs(tbl.cols.x) do
  lo[c], hi[c] = math.huge, -math.huge
  for _, r in ipairs(tbl.rows) do
    local v = r[c.at]
    if type(v) == "number" then
      lo[c], hi[c] = math.min(lo[c], v), math.max(hi[c], v) end end end

local K = 5
local function score(r)
  local near = ezr.slice(ezr.keysort(tbl.rows,
                 function(z) return tbl:distx(r, z) end), 1, K)
  local worst, why = -1, nil
  for _, c in ipairs(tbl.cols.x) do
    local v, s = r[c.at], 0
    if v == "?" then s = 0
    elseif type(v) ~= "number" then s = 100       -- not even a number
    else
      local sd = c:div() + 1E-32
      local m  = ezr.adds(ezr.map(near, c.at)).mu
      s = math.abs(v - m) / sd
      if v < lo[c] then s = s + 3 + (lo[c] - v) / sd end
      if v > hi[c] then s = s + 3 + (v - hi[c]) / sd end end
    if s > worst then worst, why = s, c end end
  return worst, why end

local out, n, first = {}, 0, true
for r in ezr.csv("../../../data/suspect_reports.csv") do
  if first then first = false else
    local s, c = score(r)
    out[#out+1] = {row = n, s = s, c = c, v = r[c.at]}
    n = n + 1 end end
out = ezr.keysort(out, function(x) return -x.s end)

print("Labelled players: 0 (no goals needed to spot entry errors)")
print(("Reports checked: %d against %d known players"):format(n, #tbl.rows))
print(("\n%5s %7s  %-20s %8s %8s"):format("row", "score", "odd stat", "value", "pool"))
local picks = {}
for k = 1, math.min(10, #out) do
  local x = out[k]
  picks[#picks+1] = x.row
  print(("%5d %7.2f  %-20s %8s %8s"):format(x.row, x.s, x.c.name,
    tostring(x.v), ezr.show(lo[x.c]) .. ".." .. ezr.show(hi[x.c]))) end
print('{"suspects": [' .. table.concat(picks, ", ") .. ']}')
