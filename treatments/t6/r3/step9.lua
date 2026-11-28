-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Earlier steps are scripts, not modules. Requiring them would run them and
-- spend the label budget, so this file repeats their ezr calls instead.
-- No labels are needed here, because only the free columns are checked.
-- 1. Load scout1000 with ezr.Tbl (as in every step). Its NUM columns give
--    each stat's sd.
-- 2. For each suspect report, find its 5 nearest scout1000 players using
--    ezr's distx over the free columns (as step2's kNN does). distx clamps
--    each column's z-score at 3, so one wild cell cannot pull the
--    neighbours far.
-- 3. For each column, measure how far the report's value sits from its
--    neighbours' mean, in sd units of that column. The report's suspicion
--    score is its worst column. A real player can be extreme, but his stats
--    agree with each other. A typo makes one stat clash with all the rest.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))

-- 1. read the new reports
local it = ezr.csv("../../../data/suspect_reports.csv")
it() -- header
local reports = {}
for row in it do reports[#reports+1] = row end

-- 2+3. score each report by its worst column against its 5 nearest players
local scored = {}
for id, row in ipairs(reports) do
  local near = ezr.slice(ezr.keysort(tbl.rows, function(r)
    return tbl:distx(row, r) end), 1, 5)
  local worst = {0}
  for _, c in ipairs(tbl.cols.x) do
    local v = row[c.at]
    if type(v) == "number" then
      local mu = ezr.adds(ezr.map(near, function(r) return r[c.at] end)).mu
      local z  = math.abs(v - mu) / (c:div() + 1e-32)
      if z > worst[1] then worst = {z, c, v, mu} end
    elseif v ~= "?" then
      worst = {math.huge, c, v, 0} end end  -- non-numeric cell
  scored[#scored+1] = {id=id-1, z=worst[1], c=worst[2], v=worst[3], mu=worst[4]} end
scored = ezr.keysort(scored, function(s) return -s.z end)

-- 4. report
print(("Checked %d reports against %d known players (no labels spent)"):format(
  #reports, #tbl.rows))
print("\nrank  row  column                value  nbrMean   zGap")
local out = {}
for k, s in ipairs(scored) do
  if k > 10 then break end
  out[k] = s.id
  print(("%4d %4d  %-20s %6s %8.1f %6.1f"):format(
    k, s.id, s.c and s.c.name or "-", tostring(s.v), s.mu or 0, s.z)) end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
