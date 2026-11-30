-- step1.lua : "Find me unusually good young players"
-- Active learning: spend at most 50 oracle labels.
--   1. ezr's acquirer spends 40 labels, guided by the free columns.
--   2. A tree is grown on those 40 labelled players.
--   3. The tree ranks the 960 unlabelled players.
--   4. We buy labels for that tree's top 10 picks (10 more labels).
--   5. Every labelled player is sorted by distance to heaven
--      (high OVR, low Age). The best 10 are the answer.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH  = "../../../data/scout1000.csv"
local FIRST = 40   -- labels spent by the acquirer
local CHECK = 10   -- labels spent checking the tree's favourites

ezr.srand(ezr.the.seed)

-- Load the data. Remember each row's 0-based row number.
local src, idx = {}, {}
local n = -1
for row in ezr.csv(PATH) do
  src[#src+1] = row
  if n >= 0 then idx[row] = n end
  n = n + 1
end
local tbl = ezr.Tbl(src)

-- Labels come from the oracle, looked up by row number.
-- tbl.model only needs to be truthy, so that disty() calls label().
tbl.model = true
tbl.label = function(self, row)
  local got = oracle.label(idx[row])
  for _, y in ipairs(self.cols.y) do
    row[y.at] = y:add(got[y.name])
  end
  return row
end

local function labelled(row)
  return row[tbl.cols.y[1].at] ~= "?"
end

-- 1. Acquire labels with ezr's acquirer.
local lab = tbl:acquirer(FIRST)
print(("acquirer labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

-- 2. Grow a tree on the labelled players.
local tree = ezr.Tree(tbl, lab)
print("\ntree learned from labelled players (lower d2h is better):")
tree:show(tbl)

-- 3. Rank the unlabelled players by the tree's guess.
local unl = {}
for _, r in ipairs(tbl.rows) do
  if not labelled(r) then unl[#unl+1] = r end
end
unl = ezr.keysort(unl, function(r) return tree:leaf(tbl, r) end)

-- 4. Buy labels for the tree's favourites, without going over 50.
local left = math.min(CHECK, 50 - oracle.spent())
for j = 1, left do
  if unl[j] then
    tbl:disty(unl[j])
    lab[#lab+1] = unl[j]
  end
end
print(("\ntotal labels spent: %d"):format(oracle.spent()))

-- 5. Sort every labelled player by distance to heaven.
-- Normalisation uses the stats of all labels, so compute the
-- distances again here.
local all = {}
for _, r in ipairs(tbl.rows) do
  if labelled(r) then all[#all+1] = r end
end
local best = ezr.keysort(all, function(r) return tbl:disty(r) end)

local ovrAt, ageAt
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovrAt = y.at end
  if y.name == "Age-" then ageAt = y.at end
end

print("\nUnusually good young players (best first):")
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local picks = {}
for j = 1, math.min(10, #best) do
  local r = best[j]
  picks[#picks+1] = idx[r]
  print(("%4d %6d %5s %5s %6.3f"):format(
    j, idx[r], tostring(r[ovrAt]), tostring(r[ageAt]), tbl:disty(r)))
end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
