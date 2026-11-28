-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- Buy OVR+ for the 10 youngsters plus 40 random players (as in step2),
-- then build step2's OVR+ guesser: the mean of an ezr Tree leaf and the
-- 3 nearest labelled neighbours (ezr distx). For each youngster, raise
-- one free stat at a time by up to 10 points (capped at the pool max for
-- that stat), and re-guess OVR+. The stat whose rise lifts the guess most
-- is the advice. Ties are broken by that stat's slope against OVR+ over
-- the labelled players, times the size of the rise.
-- (Earlier steps are scripts that spend budget when run, so we reuse ezr
-- directly in the same style instead of requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
local ovr
for _, c in ipairs(tbl.cols.y) do if c.name == "OVR+" then ovr = c.at end end

local kids = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

-- label the youngsters, then a random spread of others (as in step2)
local lab, isKid, ids = {}, {}, {}
local function buy(j)
  local r, y = tbl.rows[j+1], oracle.label(j)
  for _, c in ipairs(tbl.cols.y) do r[c.at] = y[c.name] end
  lab[#lab+1] = r end
for _, j in ipairs(kids) do isKid[j] = true; buy(j) end
for j = 0, #tbl.rows - 1 do if not isKid[j] then ids[#ids+1] = j end end
for _, j in ipairs(ezr.some(ids, ezr.the.budget - #kids)) do buy(j) end

local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(tbl, lab, Y)

-- step2's guesser; `self` is left out of the neighbours
local function guess(r, self)
  local near, s, k = ezr.keysort(lab, function(z) return tbl:distx(r, z) end), 0, 0
  for _, z in ipairs(near) do
    if z ~= self then s, k = s + z[ovr], k + 1 end
    if k == 3 then break end end
  return (tree:leaf(tbl, r) + s / k) / 2 end

-- per stat: pool max, and slope of OVR+ on that stat over the labels
local top, slope = {}, {}
for _, c in ipairs(tbl.cols.x) do
  local hi = -math.huge
  for _, r in ipairs(tbl.rows) do if r[c.at] ~= "?" and r[c.at] > hi then hi = r[c.at] end end
  top[c] = hi
  local o, sxy, sxx = ezr.adds(ezr.map(lab, ovr)), 0, 0
  for _, r in ipairs(lab) do
    local dx = r[c.at] - c.mu
    sxy, sxx = sxy + dx * (r[ovr] - o.mu), sxx + dx * dx end
  slope[c] = sxy / (sxx + 1E-32) end

print("Labelled players: " .. oracle.spent())
print(("\n%5s %5s %7s  %-20s %5s %7s %7s"):format(
  "row", "OVR+", "guess", "work on", "+pts", "newGuess", "gain"))
local advice = {}
for _, j in ipairs(kids) do
  local r = tbl.rows[j+1]
  local now, best = guess(r, r), nil
  for _, c in ipairs(tbl.cols.x) do
    local v = r[c.at]
    local up = v == "?" and 0 or math.min(10, top[c] - v)
    if up > 0 then
      local s = ezr.copy(r); s[c.at] = v + up
      local g = guess(s, r)
      local key = (g - now) + 0.001 * slope[c] * up
      if not best or key > best.key then
        best = {key=key, c=c, up=up, g=g} end end end
  advice[#advice+1] = ('"%d": "%s"'):format(j, best.c.name)
  print(("%5d %5s %7.1f  %-20s %5s %7.1f %+7.2f"):format(j, tostring(r[ovr]),
    now, best.c.name, tostring(best.up), best.g, best.g - now)) end

print('{"advice": {' .. table.concat(advice, ", ") .. '}}')
