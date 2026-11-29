-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- Buy OVR+ for the 10 youngsters plus 40 diverse players (greedy farthest-point,
-- as in step2), grow an ezr Tree on OVR+ (as in step2/step5), then for each
-- youngster try raising each free stat by one standard deviation (capped at
-- the best value seen) and ask the tree for his new OVR. The stat with the
-- biggest guessed gain wins. Ties (trees are step functions) are broken with
-- ezr's discretizer (as in step5): the column whose best cut the youngster sits
-- below, with the largest OVR jump across that cut.
-- (Earlier steps are scripts that spend their own labels, so ezr is reused.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t   = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local ovr = t.cols.y[1].name == "OVR+" and t.cols.y[1] or t.cols.y[2]
local age = ovr == t.cols.y[1] and t.cols.y[2] or t.cols.y[1]
local kids = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

-- the youngsters first, then greedy farthest-point picks up to 50
local pick, near, chosen = {}, {}, {}
local function take(j,    r)
  pick[#pick+1], chosen[j] = j, true
  r = t.rows[j]
  for k, s in ipairs(t.rows) do
    local d = t:distx(r, s)
    if near[k] == nil or d < near[k] then near[k] = d end end end
for _, k in ipairs(kids) do take(k + 1) end
while #pick < 50 do
  local bj, bd = nil, -1
  for k = 1, #t.rows do
    if not chosen[k] and near[k] > bd then bj, bd = k, near[k] end end
  take(bj) end

-- buy the goals
local lab = {}
for _, j in ipairs(pick) do
  local r, y = t.rows[j], oracle.label(j - 1)
  r[ovr.at], r[age.at] = y["OVR+"], y["Age-"]
  lab[#lab+1] = r end
local tl = t:clone(lab)
local Y  = function(r) return r[ovr.at] end

local tree = ezr.Tree(tl, lab, Y)
tree:show(tl)
print(("\nlabels spent: %d\n"):format(oracle.spent()))

-- per column: best cut on OVR+ and the OVR jump across it; also max seen
local cut, jump, top = {}, {}, {}
for _, c in ipairs(t.cols.x) do
  top[c.at] = -math.huge
  for _, r in ipairs(t.rows) do top[c.at] = math.max(top[c.at], r[c.at]) end
  local best = ezr.least()
  tl:cuts(lab, c, Y, ezr.Num, best)
  local b = best()
  if b then
    local lo, hi = tl:divide(lab, c, b[3])
    cut[c.at] = b[3]
    jump[c.at] = ezr.adds(ezr.map(hi, Y)).mu - ezr.adds(ezr.map(lo, Y)).mu end end

print(("%5s %5s %5s %8s  %-22s %6s %6s"):format("row", "OVR", "Age", "guess",
      "work on", "+gain", "jump"))
local out = {}
for _, k in ipairs(kids) do
  local r    = t.rows[k + 1]
  local base = tree:leaf(tl, r)
  local bc, bg, bj = nil, -math.huge, -math.huge
  for _, c in ipairs(t.cols.x) do
    if r[c.at] < top[c.at] then
      local r2 = ezr.copy(r)
      r2[c.at] = math.min(top[c.at], r[c.at] + c:div())
      local g = tree:leaf(tl, r2) - base
      local j = (cut[c.at] and r[c.at] <= cut[c.at]) and jump[c.at] or -math.huge
      if g > bg + 1e-9 or (math.abs(g - bg) <= 1e-9 and j > bj) then
        bc, bg, bj = c, g, j end end end
  print(("%5d %5s %5s %8.2f  %-22s %6.2f %6s"):format(k, tostring(r[ovr.at]),
        tostring(r[age.at]), base, bc.name, bg,
        bj > -math.huge and ("%.2f"):format(bj) or "-"))
  out[#out+1] = ('"%d": "%s"'):format(k, bc.name) end

print('{"advice": {' .. table.concat(out, ", ") .. '}}')
