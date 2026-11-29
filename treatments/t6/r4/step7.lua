-- step7.lua: "Show me the best trade-offs between how good a player is and
-- how young he is"
-- Spend the 50-label budget with ezr's active learner (as in step1/4/6), which
-- steers labels toward good (high OVR, low Age) players. Among the labelled
-- players, keep the Pareto front: those no other labelled player beats on both
-- goals (OVR at least as high AND Age at least as low, better on one).
-- The front is printed from best-rated (older) to youngest (lower-rated).
-- (Earlier steps are scripts that spend their own labels, so ezr is reused.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model
local ovr = t.cols.y[1].name == "OVR+" and t.cols.y[1] or t.cols.y[2]
local age = ovr == t.cols.y[1] and t.cols.y[2] or t.cols.y[1]

local idx = {}                          -- row ref -> 0-based row number
for j, r in ipairs(t.rows) do idx[r] = j - 1 end

local lab = t:acquirer(50)              -- 50 labels, best first
print(("labels spent: %d\n"):format(oracle.spent()))

-- Pareto front over the labelled players
local function dominates(a, b)
  local o1, o2, a1, a2 = a[ovr.at], b[ovr.at], a[age.at], b[age.at]
  return o1 >= o2 and a1 <= a2 and (o1 > o2 or a1 < a2) end

local front = {}
for _, r in ipairs(lab) do
  local beaten = false
  for _, s in ipairs(lab) do
    if s ~= r and dominates(s, r) then beaten = true; break end end
  if not beaten then front[#front+1] = r end end
front = ezr.keysort(front, function(r) return -r[ovr.at] + r[age.at] / 1000 end)

print(("%5s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
local out = {}
for _, r in ipairs(front) do
  print(("%5d %5s %5s %6.3f"):format(idx[r], tostring(r[ovr.at]),
        tostring(r[age.at]), t:disty(r)))
  out[#out+1] = idx[r] end
print(("\n%d players on the trade-off front (of %d labelled)"):format(
      #front, #lab))
print('{"front": [' .. table.concat(out, ", ") .. ']}')
