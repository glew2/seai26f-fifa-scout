-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- Earlier steps are scripts, not modules, so requiring them would rerun them.
-- This step reuses the same ezr calls they use: Tbl, csv, keysort, disty.
-- The answer is the Pareto front on the two goals (high OVR+, low Age-).
-- A player is on the front when no other player is at least as good on
-- both goals and strictly better on one. Players with identical goals both
-- stay on the front.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

-- does a beat b? (OVR+ higher is better, Age- lower is better)
local function dominates(a, b)
  local o1, o2, a1, a2 = a[ovr.at], b[ovr.at], a[age.at], b[age.at]
  return o1 >= o2 and a1 <= a2 and (o1 > o2 or a1 < a2) end

local front = {}
for _, r in ipairs(tbl.rows) do
  local beaten = false
  for _, s in ipairs(tbl.rows) do
    if dominates(s, r) then beaten = true; break end end
  if not beaten then ezr.push(front, r) end end

-- best rated first, then youngest first
front = ezr.keysort(front, function(r) return -r[ovr.at] * 1000 + r[age.at] end)

print(("%5s %5s %5s %6s"):format("row", ovr.name, age.name, "d2h"))
local picks = {}
for _, r in ipairs(front) do
  picks[#picks+1] = idx[r]
  print(("%5d %5s %5s %6.3f"):format(idx[r], ezr.show(r[ovr.at]),
        ezr.show(r[age.at]), tbl:disty(r))) end
print(("%d of %d players are on the trade-off front"):format(#front, #tbl.rows))

print('{"front": [' .. table.concat(picks, ", ") .. ']}')
