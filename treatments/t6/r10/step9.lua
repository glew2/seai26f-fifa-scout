-- step9.lua: "Spot a player whose stats look like a data entry error"
-- No labels needed: the goals are not used, so the oracle budget stays at 0.
-- Each suspect report is compared with its K nearest players in scout1000
-- (ezr distx, as in step2/step8's knn). A real player's stats agree with
-- players like him, but a typo (e.g. 17 for 71, or 700 for 70) does not.
-- For each column the gap |value - neighbours' mean| is measured in that
-- column's sd (ezr NUM:div) over scout1000. A report's suspicion is its
-- worst gap. Cells that are not numbers are maximally suspicious.
-- (Earlier steps run on require, so their few lines are repeated here.)
local ezr    = require"ezr"
local oracle = require"oracle"

local K, TOP = 5, 10

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))

-- 1. read the reports; anything non-numeric becomes "?" for distances
local src, reports = ezr.csv("../../../data/suspect_reports.csv"), {}
src()                                            -- skip header
for row in src do ezr.push(reports, row) end

-- 2. score each report against its nearest known players
local scored = {}
for j, row in ipairs(reports) do
  local clean, bad = ezr.copy(row), nil
  for _, c in ipairs(t.cols.x) do
    if type(row[c.at]) ~= "number" then
      clean[c.at] = "?"; bad = bad or c.name end
  end
  local near = ezr.slice(ezr.keysort(t.rows,
                 function(r) return t:distx(clean, r) end), 1, K)
  local worst = {z = -1}
  if bad then worst = {z = math.huge, name = bad, v = row[ezr.slice(t.cols.x,1,1)[1].at]}
    for _, c in ipairs(t.cols.x) do
      if c.name == bad then worst.v = row[c.at] end end
  else
    for _, c in ipairs(t.cols.x) do
      local nb = ezr.adds(ezr.map(near, c.at))
      local z  = math.abs(row[c.at] - nb.mu) / (c:div() + 1e-32)
      if z > worst.z then
        worst = {z = z, name = c.name, v = row[c.at], mu = nb.mu} end
    end
  end
  ezr.push(scored, {id = j - 1, z = worst.z, name = worst.name,
                    v = worst.v, mu = worst.mu})
end
scored = ezr.keysort(scored, function(s) return -s.z end)

-- 3. report: most suspicious first
print(("labels spent: %d   reports checked: %d"):format(
  oracle.spent(), #reports))
print(("%4s %4s %8s  %-22s %8s %10s"):format(
  "rank", "row", "score", "odd column", "value", "neighbours"))
local out = {}
for k, s in ipairs(scored) do
  if k > TOP then break end
  print(("%4d %4d %8s  %-22s %8s %10s"):format(k, s.id,
    s.z == math.huge and "inf" or ezr.show(s.z), s.name,
    tostring(s.v), s.mu and ezr.show(s.mu) or "-"))
  out[#out + 1] = tostring(s.id)
end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
