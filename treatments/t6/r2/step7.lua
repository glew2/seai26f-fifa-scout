-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- The Pareto front on the two goals (OVR+ high, Age- low): a player is
-- on it if no other player is at least as good on both goals and
-- strictly better on one. Players on the front are listed best OVR first.
-- (Earlier steps are scripts, not modules, so only ezr is required.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local Y   = tbl:Y()

local id = {}                       -- row ref -> 0-based row number
for j, r in ipairs(tbl.rows) do id[r] = j - 1 end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c else age = c end end

-- sweep: highest OVR first, youngest first within an OVR level
local rows = ezr.keysort(tbl.rows, function(r)
  return -r[ovr.at] * 1000 + r[age.at] end)

local front, youngest, j = {}, math.huge, 1
while j <= #rows do
  local o, m = rows[j][ovr.at], rows[j][age.at] -- youngest at this OVR
  while j <= #rows and rows[j][ovr.at] == o do
    if rows[j][age.at] == m and m < youngest then
      ezr.push(front, rows[j]) end
    j = j + 1 end
  youngest = math.min(youngest, m) end

print(("Players: %d   on the trade-off front: %d"):format(
  #tbl.rows, #front))
print(("%6s %5s %4s %6s"):format("row", "OVR", "Age", "d2h"))
local picks = {}
for k, r in ipairs(front) do
  picks[k] = id[r]
  print(("%6d %5s %4s %6.3f"):format(
    id[r], ezr.show(r[ovr.at]), ezr.show(r[age.at]), Y(r))) end

print('{"front": [' .. table.concat(picks, ", ") .. ']}')
