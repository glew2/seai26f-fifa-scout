-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- Label 40 players by active learning (ezr acquirer, as in step1). Grow
-- one ezr Tree per goal (OVR+, Age-) on those labels, and guess both goals
-- for the 960 unlabelled players. Buy the 10 whose guesses are dominated
-- by the fewest others. The answer is the Pareto front of all 50 labelled
-- players: nobody else there is both at least as good and at least as
-- young, and strictly better on one of the two.
-- (Earlier steps are scripts that spend budget when run, so we reuse ezr
-- directly in the same style instead of requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows, idx = {}, {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
for j = 2, #rows do idx[rows[j]] = j - 2 end
tbl.model = oracle.model
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

-- p dominates q: rating >= and age <=, and strictly better on one of them
local function dom(p, q)
  return p[1] >= q[1] and p[2] <= q[2] and (p[1] > q[1] or p[2] < q[2]) end

local check = 10
local lab   = tbl:acquirer(ezr.the.budget - check)        -- 40 labels

-- guess both goals for the unlabelled players, one tree per goal
local tO = ezr.Tree(tbl, lab, function(r) return r[ovr] end)
local tA = ezr.Tree(tbl, lab, function(r) return r[age] end)
local seen, rest, guess = {}, {}, {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(tbl.rows) do
  if not seen[r] then
    rest[#rest+1] = r
    guess[r] = {tO:leaf(tbl, r), tA:leaf(tbl, r)} end end
local beaten = {}
for _, r in ipairs(rest) do
  local n = 0
  for _, s in ipairs(rest) do if dom(guess[s], guess[r]) then n = n + 1 end end
  beaten[r] = n end
for _, r in ipairs(ezr.slice(ezr.keysort(rest,
                 function(r) return beaten[r] end), 1, check)) do
  tbl:disty(r)                                            -- buys the label
  lab[#lab+1] = r end

-- the true front among the labelled players
local front = {}
for _, r in ipairs(lab) do
  local p, ok = {r[ovr], r[age]}, true
  for _, s in ipairs(lab) do
    if s ~= r and dom({s[ovr], s[age]}, p) then ok = false; break end end
  if ok then front[#front+1] = r end end
front = ezr.keysort(front, function(r) return -r[ovr] end)

print("Labelled players: " .. oracle.spent())
print("\nBest trade-offs (no other labelled player is both better and younger):")
print(("%5s %6s %6s %6s"):format("row", "OVR+", "Age-", "d2h"))
local picks = {}
for _, r in ipairs(front) do
  picks[#picks+1] = idx[r]
  print(("%5d %6s %6s %6.3f"):format(idx[r], tostring(r[ovr]),
        tostring(r[age]), tbl:disty(r))) end
print(("\nFront size: %d of %d labelled players"):format(#front, #lab))
print('{"front": [' .. table.concat(picks, ", ") .. ']}')
