-- step7.lua: "Show me the best trade-offs between how good a player is and
-- how young he is"
-- Label players with ezr: most of the budget goes to ezr's acquirer (as in
-- step1/step4/step6, it hunts high-OVR young players), the rest to a random
-- spread (as in step2/step5) so the extremes of the trade-off are seen too.
-- The answer is the Pareto front of the labelled players: those that no other
-- labelled player beats on both OVR+ (higher) and Age- (younger) at once.
-- (Earlier steps run on require, so their few lines are repeated here.)
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, EXPLORE = 50, 30

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local id = {}                                    -- row table -> 0-based row number
for j, r in ipairs(t.rows) do id[r] = j - 1 end
local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

-- 1. explore: ezr's acquirer (as in step1), then a random spread (as in step2)
local lab = t:acquirer(EXPLORE)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(ezr.shuffle(t.rows)) do
  if #lab >= BUDGET then break end
  if not seen[r] then seen[r] = true; ezr.push(lab, r); t:disty(r) end
end

-- 2. Pareto front: keep players no one beats on both goals
local function dominates(a, b)
  return a[ovr] >= b[ovr] and a[age] <= b[age]
     and (a[ovr] > b[ovr] or a[age] < b[age]) end
local front = {}
for _, b in ipairs(lab) do
  local ok = true
  for _, a in ipairs(lab) do
    if dominates(a, b) then ok = false; break end end
  if ok then ezr.push(front, b) end
end
front = ezr.keysort(front, function(r) return -r[ovr] end)

-- 3. report: best-rated first; each step down trades rating for youth
print(("labels spent: %d   front size: %d of %d labelled"):format(
  oracle.spent(), #front, #lab))
print(("%6s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
local out = {}
for _, r in ipairs(front) do
  print(("%6d %5s %5s %6.3f"):format(
    id[r], ezr.show(r[ovr]), ezr.show(r[age]), t:disty(r)))
  out[#out + 1] = tostring(id[r])
end
print('{"front": [' .. table.concat(out, ", ") .. ']}')
