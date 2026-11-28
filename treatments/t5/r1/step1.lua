-- step1.lua: "Find me unusually good young players"
-- Spend at most 50 labels to find players with high OVR+ and low Age-.
--   1. active learning (ezr acquirer) spends ~40 labels, steering toward
--      the "heaven" pole (high OVR, young age) using only the free columns;
--   2. grow a regression tree on those labels (target = distance to heaven);
--   3. use the tree to rank every unlabelled player, then spend the rest
--      of the budget checking the most promising ones;
--   4. report the 10 best labelled players, best first.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local CHECK  = 10           -- labels reserved for checking tree predictions

ezr.srand(ezr.the.seed)

-- load data; remember each row's position (row 0 = first data row)
local tbl = ezr.Tbl(ezr.csv(PATH))
tbl.model = oracle.model
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end

-- column positions of the goals
local ovrAt, ageAt
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovrAt = y.at end
  if y.name == "Age-" then ageAt = y.at end
end

-- 1. active learning
local lab = tbl:acquirer(BUDGET - CHECK)
print(("acquirer labelled %d players (spent %d)"):format(#lab, oracle.spent()))

-- 2. tree over labelled rows (predicts distance-to-heaven)
local tree = ezr.Tree(tbl, lab)

-- 3. rank unlabelled rows by predicted loss; label the most promising
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local pool = {}
for _, r in ipairs(tbl.rows) do
  if not seen[r] and r[ovrAt] == "?" then pool[#pool+1] = r end
end
pool = ezr.keysort(pool, function(r) return tree:leaf(tbl, r) end)
for _, r in ipairs(pool) do
  if oracle.spent() >= BUDGET then break end
  tbl:disty(r)                      -- buys the label
  seen[r] = true
  lab[#lab+1] = r
end
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))

-- 4. final ranking over everything we actually know
local labelled = {}
for _, r in ipairs(tbl.rows) do
  if r[ovrAt] ~= "?" then labelled[#labelled+1] = r end
end
local best = ezr.keysort(labelled, tbl:Y())

print("")
print("Unusually good young players (best first):")
print(("%4s %6s %6s %6s %8s"):format("rank", "row", "OVR+", "Age-", "d2h"))
local picks = {}
for k = 1, math.min(10, #best) do
  local r = best[k]
  picks[#picks+1] = idx[r]
  print(("%4d %6d %6s %6s %8.3f"):format(
    k, idx[r], ezr.show(r[ovrAt]), ezr.show(r[ageAt]), tbl:disty(r)))
end

-- context: averages across all labelled players
local ovr, age = ezr.Num(), ezr.Num()
for _, r in ipairs(labelled) do ovr:add(r[ovrAt]); age:add(r[ageAt]) end
print(("\nlabelled sample: mean OVR %.1f, mean age %.1f (n=%d)")
      :format(ovr.mu, age.mu, ovr.n))

local out = {}
for _, p in ipairs(picks) do out[#out+1] = tostring(p) end
print('{"picks": [' .. table.concat(out, ", ") .. ']}')
