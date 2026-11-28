-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- Same model as step2: regression trees on OVR+ (deeper than default).
-- To smooth out the tree's steps, we bag 10 trees, each grown on a random
-- 80% of the players. For each youngster and each stat, we raise the stat
-- by 5, 10, 15, then 20 points. The raise is capped at the best value seen
-- for that stat. We then average the predicted OVR+ gain over all trees and
-- all raises. The advice is the stat with the biggest average gain.
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

ezr.the.maxd = 8  -- as in step2, deeper for regression

local KIDS  = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local BUMPS = {5, 10, 15, 20}
local BAGS  = 10

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end end
local Y = function(r) return r[ovr] end

-- best value seen per stat (the cap for any raise)
local top = {}
for _, c in ipairs(tbl.cols.x) do
  top[c.at] = -math.huge
  for _, r in ipairs(tbl.rows) do top[c.at] = math.max(top[c.at], r[c.at]) end end

-- bagged trees, as in step2
local trees = {}
for b = 1, BAGS do
  local rows = ezr.shuffle(tbl.rows)
  trees[b] = ezr.Tree(tbl, ezr.slice(rows, 1, math.floor(0.8 * #rows)), Y) end
local function guess(r)
  return ezr.sum(trees, function(t) return t:leaf(tbl, r) end) / #trees end

print(("%-5s %5s %5s %6s  %-22s %6s"):format(
  "row", "OVR", "Age", "model", "work on", "gain"))
local js = {}
for _, id in ipairs(KIDS) do
  local r     = tbl.rows[id + 1]
  local base  = guess(r)
  local best  = {gain = -math.huge}
  for _, c in ipairs(tbl.cols.x) do
    local gain, old = 0, r[c.at]
    for _, b in ipairs(BUMPS) do
      local t = ezr.copy(r)
      t[c.at] = math.max(old, math.min(top[c.at], old + b))
      gain = gain + (guess(t) - base) / #BUMPS end
    if gain > best.gain then best = {gain = gain, col = c} end end
  print(("%-5d %5s %5s %6.2f  %-22s %6.2f"):format(id, ezr.show(r[ovr]),
    ezr.show(r[age]), base, best.col.name, best.gain))
  js[#js + 1] = ('"%d": "%s"'):format(id, best.col.name) end

print('{"advice": {' .. table.concat(js, ", ") .. '}}')
