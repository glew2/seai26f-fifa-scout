-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- The Pareto front over the two goals (OVR+ maximized, Age- minimized):
-- players that no other player beats on both at once, meaning at least as
-- good and at least as young, and strictly better on one of the two.
-- The front is listed from best OVR down to youngest. Each player's d2h
-- (step1's distance to heaven) is shown as well.
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

-- row object -> row number (0-based, data rows only)
local id = {}
for i, r in ipairs(tbl.rows) do id[r] = i - 1 end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end end

-- does a beat b? (at least as good on both goals, strictly better on one)
local function beats(a, b)
  return a[ovr] >= b[ovr] and a[age] <= b[age]
     and (a[ovr] > b[ovr] or a[age] < b[age]) end

local front = {}
for _, r in ipairs(tbl.rows) do
  local ok = true
  for _, s in ipairs(tbl.rows) do
    if beats(s, r) then ok = false; break end end
  if ok then front[#front + 1] = r end end

-- best OVR first; among equal OVR, youngest first
front = ezr.keysort(front, function(r) return -r[ovr] * 1000 + r[age] end)

print(("%-5s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
local picks = {}
for _, r in ipairs(front) do
  picks[#picks + 1] = id[r]
  print(("%-5d %5s %5s %6.3f"):format(
    id[r], ezr.show(r[ovr]), ezr.show(r[age]), tbl:disty(r))) end
print(("%d players on the trade-off front (of %d)"):format(
  #front, #tbl.rows))

print('{"front": [' .. table.concat(picks, ", ") .. ']}')
