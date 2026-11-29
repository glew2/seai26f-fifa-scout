-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So this file calls ezr directly, and it needs no
-- labels at all, because errors show up in the free columns.
-- For each report, find its K nearest players in scout1000 with ezr's
-- distx. distx caps each cell's z at 3, so one bad cell cannot drag the
-- match far. Then score each cell by how far it sits from its neighbours'
-- mean, in column sd units. A cell that is wrong disagrees with players
-- who match on every other stat. A non-numeric cell, or a value outside
-- scout1000's range, counts as extra suspicious. The suspects are the rows
-- whose worst cell is more than LIMIT sd off.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local K, LIMIT = 10, 3

-- scout1000's range per free column
local lo, hi = {}, {}
for _, c in ipairs(tbl.cols.x) do
  lo[c], hi[c] = math.huge, -math.huge
  for _, r in ipairs(tbl.rows) do
    local x = r[c.at]
    if type(x) == "number" then
      lo[c], hi[c] = math.min(lo[c], x), math.max(hi[c], x) end end end

-- score one report: its worst cell, and which column that cell is in
local function score(r)
  for _, c in ipairs(tbl.cols.x) do
    local x = r[c.at]
    if x ~= "?" and type(x) ~= "number" then
      return 99, c.name, x end end
  local near = ezr.slice(ezr.keysort(tbl.rows,
                 function(s) return tbl:distx(r, s) end), 1, K)
  local worst, col, val = 0, "-", "-"
  for _, c in ipairs(tbl.cols.x) do
    local x = r[c.at]
    if x ~= "?" then
      local mu = ezr.adds(ezr.map(near, function(s) return s[c.at] end)).mu
      local z  = math.abs(x - mu) / (c:div() + 1e-32)
      if x < lo[c] or x > hi[c] then z = z + LIMIT end  -- impossible value
      if z > worst then worst, col, val = z, c.name, x end end end
  return worst, col, val end

-- check every report (header is skipped)
local all, n, first = {}, 0, true
for r in ezr.csv("../../../data/suspect_reports.csv") do
  if first then first = false else
    local s, col, val = score(r)
    all[#all+1] = {row = n, s = s, col = col, val = val}
    n = n + 1 end end
all = ezr.keysort(all, function(p) return -p.s end)

print(("labels spent: %d"):format(oracle.spent()))
print(("reports checked: %d; suspect if a cell is > %d sd from its %d nearest players"):format(
      n, LIMIT, K))
print("  row  score  odd column          value")
local out = {}
for k = 1, math.min(10, #all) do
  local p = all[k]
  local flag = p.s > LIMIT
  if flag then out[#out+1] = p.row end
  print(("%5d %6.2f  %-18s %6s  %s"):format(p.row, p.s, p.col,
        tostring(type(p.val) == "number" and ezr.round(p.val) or p.val),
        flag and "SUSPECT" or "")) end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
