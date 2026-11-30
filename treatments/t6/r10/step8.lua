-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- Same model as step2: label a random spread of players, then guess OVR+ as
-- the average of an ezr regression tree on OVR+ and a 3-nearest-neighbour
-- mean (ezr distx). For each youngster, raise one stat at a time by one
-- standard deviation (capped at the best value seen in scout1000) and ask
-- the model how much his guessed OVR+ goes up. The stat with the biggest
-- gain is the advice. Ties (common, as the tree is piecewise) are broken by
-- how strongly that stat tracks OVR+ among the labelled players.
-- (Earlier steps run on require, so their few lines are repeated here.)
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, K = 50, 3
local KIDS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local ovr
for _, c in ipairs(t.cols.y) do if c.name == "OVR+" then ovr = c.at end end

-- 1. label and learn (as in step2)
local lab = ezr.some(t.rows, BUDGET)
for _, r in ipairs(lab) do t:disty(r) end
local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(t, lab, Y)

local function knn(row)
  local near = ezr.slice(ezr.keysort(lab, function(r) return t:distx(row, r) end), 1, K)
  local num, den = 0, 0
  for _, r in ipairs(near) do
    local w = 1 / (t:distx(row, r) + 1e-6)
    num, den = num + w * r[ovr], den + w
  end
  return num / den
end
local function guess(r) return (tree:leaf(t, r) + knn(r)) / 2 end

-- 2. per-column helpers: highest value seen, and correlation with OVR+
local hi, corr = {}, {}
local o = ezr.adds(ezr.map(lab, Y))
for _, c in ipairs(t.cols.x) do
  local m = -math.huge
  for _, r in ipairs(t.rows) do m = math.max(m, r[c.at]) end
  hi[c.at] = m
  local x, s = ezr.adds(ezr.map(lab, c.at)), 0
  for _, r in ipairs(lab) do s = s + (r[c.at] - x.mu) * (r[ovr] - o.mu) end
  corr[c.at] = s / ((#lab - 1) * x:div() * o:div() + 1e-32)
end

-- 3. what-if: raise each stat in turn, keep the biggest predicted gain
print(("labels spent: %d"):format(oracle.spent()))
print(("%5s %7s  %-22s %6s %7s"):format("row", "now", "work on", "to", "gain"))
local out = {}
for _, i in ipairs(KIDS) do
  local row  = t.rows[i + 1]
  local base = guess(row)
  local best
  for _, c in ipairs(t.cols.x) do
    local v = row[c.at]
    local to = math.min(hi[c.at], v + c:div())
    if to > v then
      local r2 = ezr.copy(row)
      r2[c.at] = to
      local gain = guess(r2) - base
      local score = gain + 1e-3 * corr[c.at]
      if not best or score > best.score then
        best = {score=score, gain=gain, name=c.name, to=to} end
    end
  end
  print(("%5d %7.1f  %-22s %6s %7.2f"):format(
    i, base, best.name, ezr.show(best.to), best.gain))
  out[#out + 1] = ('"%d": "%s"'):format(i, best.name)
end
print('{"advice": {' .. table.concat(out, ", ") .. '}}')
