-- step1.lua: "Find me unusually good young players"
-- Active learning (ezr acquirer) labels 40 players chosen from the free
-- columns. A tree learnt on those ranks the unlabelled rest. The tree's
-- top 10 are labelled too (50 labels in total). The best 10 of all the
-- labelled players, ranked by distance to heaven (high OVR, low Age),
-- are the picks.
local ezr    = require"ezr"
local oracle = require"oracle"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local idx = {}                          -- row ref -> 0-based row number
for j, r in ipairs(t.rows) do idx[r] = j - 1 end

local lab  = t:acquirer(40)             -- 40 labels, best first
local tree = ezr.Tree(t, lab)
tree:show(t)

local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local rest = {}
for _, r in ipairs(t.rows) do if not seen[r] then rest[#rest+1] = r end end
local guess = ezr.keysort(rest, function(r) return tree:leaf(t, r) end)
for _, r in ipairs(ezr.slice(guess, 1, 10)) do lab[#lab+1] = r end

local best = ezr.slice(ezr.keysort(lab, t:Y()), 1, 10)
print(("\nlabels spent: %d"):format(oracle.spent()))
print(("%5s %6s %5s %5s"):format("row", "d2h", "OVR", "Age"))
local picks = {}
for _, r in ipairs(best) do
  print(("%5d %6.3f %5s %5s"):format(idx[r], t:disty(r),
        tostring(r[t.cols.y[1].at]), tostring(r[t.cols.y[2].at])))
  picks[#picks+1] = idx[r]
end
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
