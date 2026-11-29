-- step9.lua: "Spot a player whose stats look like a data entry error"
-- No labels needed: the goals are not used, so the oracle budget is untouched.
-- Each report in suspect_reports.csv is checked against the 1,000 known
-- players (scout1000) on the free columns, in two ways:
--   1. z: how far each stat sits from the population mean, in sd units
--      (this catches impossible or out-of-range values);
--   2. resid: how far each stat sits from the mean of the player's 5 nearest
--      look-alikes, found with ezr's distx, in sd units (this catches values
--      that are plausible alone but inconsistent with the rest of his stats).
-- A report's suspicion score is its worst cell on either check.
-- A missing or non-numeric cell counts as maximally suspicious.
-- (Earlier steps are scripts that spend their own labels, so ezr is reused.)
local ezr = require"ezr"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local K, TINY = 5, 1e-9

local src, reports = ezr.csv("../../../data/suspect_reports.csv"), {}
src() -- header
for r in src do reports[#reports+1] = r end

local scored = {}
for n, r in ipairs(reports) do
  local worst, wcol, why = -1, "?", ""
  local bad = false
  for _, c in ipairs(t.cols.x) do
    if type(r[c.at]) ~= "number" then
      bad, worst, wcol, why = true, math.huge, c.name, "missing" end end
  if not bad then
    local nbrs = ezr.slice(ezr.keysort(t.rows,
                   function(s) return t:distx(r, s) end), 1, K)
    for _, c in ipairs(t.cols.x) do
      local sd = c:div() + TINY
      local x  = r[c.at]
      local z  = math.abs(x - c.mu) / sd
      local nm = ezr.adds(ezr.map(nbrs, function(s) return s[c.at] end)).mu
      local e  = math.abs(x - nm) / sd
      if z > worst then worst, wcol, why = z, c.name, ("z=%.1f"):format(z) end
      if e > worst then worst, wcol, why = e, c.name,
                          ("resid=%.1f (peers ~%.0f)"):format(e, nm) end end end
  scored[#scored+1] = {row=n-1, score=worst, col=wcol, why=why,
                       val=r and tostring(r[(function()
                         for _, c in ipairs(t.cols.x) do
                           if c.name == wcol then return c.at end end
                         return 1 end)()])}
end

scored = ezr.keysort(scored, function(s) return -s.score end)

print(("checked %d reports against %d known players (labels spent: 0)\n"):format(
      #reports, #t.rows))
print(("%5s %8s  %-22s %8s  %s"):format("row", "score", "worst stat", "value", "why"))
local out = {}
for k, s in ipairs(ezr.slice(scored, 1, 10)) do
  print(("%5d %8s  %-22s %8s  %s"):format(s.row,
        s.score == math.huge and "inf" or ("%.2f"):format(s.score),
        s.col, s.val, s.why))
  out[#out+1] = s.row end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
