-- step1.lua: "Find me unusually good young players"
-- Active learning (ezr acquirer) labels some players, a tree learned
-- from those labels ranks the rest, the top-ranked unlabelled players
-- are checked with the remaining budget, and the best 10 are reported.
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, PICKS = 50, 10

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local id = {}                       -- row table -> 0-based row number
for j, r in ipairs(t.rows) do id[r] = j - 1 end

-- 1. explore: label most of the budget with ezr's active learner
local lab = t:acquirer(BUDGET - PICKS)

-- 2. learn: a tree over the labelled rows guesses everyone's distance to heaven
local tree = ezr.Tree(t, lab)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local guess = ezr.keysort(t.rows, function(r) return tree:leaf(t, r) end)

-- 3. check: spend what is left on the best-guessed unlabelled players
for _, r in ipairs(guess) do
  if oracle.spent() >= BUDGET then break end
  if not seen[r] then seen[r] = true; ezr.push(lab, r); t:disty(r) end
end

-- 4. report: all labelled players, best (high OVR, low age) first
local best = ezr.slice(ezr.keysort(lab, t:Y()), 1, PICKS)
local oc, ac = t.cols.names, nil
local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end
end
print(("labels spent: %d"):format(oracle.spent()))
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local out = {}
for k, r in ipairs(best) do
  print(("%4d %6d %5s %5s %6.3f"):format(
    k, id[r], ezr.show(r[ovr]), ezr.show(r[age]), t:disty(r)))
  out[#out + 1] = tostring(id[r])
end
print('{"picks": [' .. table.concat(out, ", ") .. ']}')
