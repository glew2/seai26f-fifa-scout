-- step10.lua: "Does our scouting method beat just picking players at random?"
-- The budget is split between two contestants, and each one names 10 players.
--   random: 10 players chosen at random from scout1000, then labelled.
--   ours:   the step1 recipe on the other 40 labels. ezr's acquirer labels 30
--           players. An ezr tree learned from those labels ranks everyone.
--           The 10 best-guessed unlabelled players are then checked. The best
--           10 labelled players are its picks.
-- The two teams are compared on d2h (distance to heaven: high OVR, young age)
-- with ezr's stats (cohen + cliffs + ks via ezr.same).
-- Verdict "yes" means our picks have lower d2h and the gap is not noise.
-- (Earlier steps run on require, so their few lines are repeated here.)
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, PICKS, RAND = 50, 10, 10

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local id = {}                                    -- row table -> 0-based row number
for j, r in ipairs(t.rows) do id[r] = j - 1 end
local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

-- 1. baseline: 10 players picked at random
local randoms = ezr.some(t.rows, RAND)
for _, r in ipairs(randoms) do t:disty(r) end    -- buys their goals

-- 2. our method (as in step1), on the remaining budget
local lab  = t:acquirer(BUDGET - RAND - PICKS)
local tree = ezr.Tree(t, lab)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local guess = ezr.keysort(t.rows, function(r) return tree:leaf(t, r) end)
for _, r in ipairs(guess) do
  if oracle.spent() >= BUDGET or #lab >= BUDGET - RAND then break end
  if not seen[r] then seen[r] = true; ezr.push(lab, r); t:disty(r) end
end
local picks = ezr.slice(ezr.keysort(lab, t:Y()), 1, PICKS)

-- 3. compare the two teams with ezr's statistics
local function d2h(rs) return ezr.sorted(ezr.map(rs, t:Y())) end
local mine, base = d2h(picks), d2h(randoms)
local same = ezr.same(mine, base)
local function means(rs)
  return ezr.adds(ezr.map(rs, ovr)).mu, ezr.adds(ezr.map(rs, age)).mu,
         ezr.adds(ezr.map(rs, t:Y())).mu end

print(("labels spent: %d"):format(oracle.spent()))
print(("%-10s %4s %7s %7s %7s"):format("team", "n", "OVR", "Age", "d2h"))
local mo, ma, md = means(picks)
local ro, ra, rd = means(randoms)
print(("%-10s %4d %7.1f %7.1f %7.3f"):format("ours", #picks, mo, ma, md))
print(("%-10s %4d %7.1f %7.1f %7.3f"):format("random", #randoms, ro, ra, rd))
print(("cohen d = %.3f   cliffs delta = %.3f   ks = %.3f"):format(
  ezr.cohen(mine, base), ezr.cliffs(mine, base), ezr.ks(mine, base)))
print("statistically same? " .. tostring(same))

print("\nour picks:")
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local out = {}
for k, r in ipairs(picks) do
  print(("%4d %6d %5s %5s %6.3f"):format(
    k, id[r], ezr.show(r[ovr]), ezr.show(r[age]), t:disty(r)))
  out[#out + 1] = tostring(id[r])
end

local verdict = (md < rd and not same) and "yes" or "no"
print('{"verdict": "' .. verdict .. '", "picks": [' ..
      table.concat(out, ", ") .. ']}')
