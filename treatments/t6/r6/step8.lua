-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- Label the youngsters and their most similar players. Then, for each youngster,
-- fit OVR on the trainable stats, weighting similar players more. Advise the stat
-- where up to 10 more points gives the biggest predicted rise.
-- (Earlier steps are scripts with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr = tbl.cols.y[1]
local ids = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

local skip = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
              ["Weak foot"]=true, ["Skill moves"]=true}
local skill
for _, c in ipairs(tbl.cols.x) do
  if c.name == "Skill moves" then skill = c end end
local function keeper(row) return row[skill.at] == 1 end

-- keepers train keeping (and reactions); outfield players train everything else
local function trainable(isKeeper)
  local out = {}
  for _, c in ipairs(tbl.cols.x) do
    local gk = c.name:find"^GK " ~= nil
    local ok
    if isKeeper then ok = gk or c.name == "Reactions"
    else ok = not gk and not skip[c.name] end
    if ok then ezr.push(out, c) end end
  return out end

local function nearest(row, rows)
  return ezr.keysort(rows, function(r) return tbl:distx(row, r) end) end

-- 1. label the youngsters, then their nearest neighbours, taking turns
local lab, seen = {}, {}
local function buy(row)
  if not seen[row] and #lab < 50 then
    seen[row] = true
    tbl:label(row)
    ezr.push(lab, row) end end

local queues = {}
for _, n in ipairs(ids) do buy(tbl.rows[n + 1]) end
for i, n in ipairs(ids) do
  local me, pool = tbl.rows[n + 1], {}
  for _, r in ipairs(tbl.rows) do
    if keeper(r) == keeper(me) then ezr.push(pool, r) end end
  queues[i] = nearest(me, pool) end
local at = 1
while #lab < 50 and at <= #tbl.rows do
  for _, q in ipairs(queues) do
    local j = 1
    while q[j] and seen[q[j]] do j = j + 1 end
    if q[j] then buy(q[j]) end end
  at = at + 1 end

-- 2. weighted ridge regression with no negative slopes (more skill never hurts)
local function fit(me, rows, lambda)
  local pool = {}
  for _, r in ipairs(rows) do
    if r ~= me and keeper(r) == keeper(me) then ezr.push(pool, r) end end
  pool = nearest(me, pool)
  local h = tbl:distx(me, pool[math.min(15, #pool)]) + 1e-6
  local w, total, ybar = {}, 0, 0
  for i, r in ipairs(pool) do
    w[i] = math.exp(-(tbl:distx(me, r) / h)^2)
    total = total + w[i]
    ybar = ybar + w[i] * r[ovr.at] end
  ybar = ybar / total
  local cols = trainable(keeper(me))
  local X, mean, slope, res = {}, {}, {}, {}
  for i, r in ipairs(pool) do res[i] = r[ovr.at] - ybar end
  for j, c in ipairs(cols) do
    local m = 0
    for i, r in ipairs(pool) do
      local v = r[c.at]
      if v == "?" then v = c:mid() end
      m = m + w[i] * v end
    mean[j], slope[j], X[j] = m / total, 0, {}
    for i, r in ipairs(pool) do
      local v = r[c.at]
      if v == "?" then v = c:mid() end
      X[j][i] = v - mean[j] end end
  for _ = 1, 100 do
    for j = 1, #cols do
      local x, old, top, bottom = X[j], slope[j], 0, lambda
      for i = 1, #pool do
        top = top + w[i] * x[i] * (res[i] + old * x[i])
        bottom = bottom + w[i] * x[i] * x[i] end
      slope[j] = math.max(0, top / bottom)
      for i = 1, #pool do res[i] = res[i] - (slope[j] - old) * x[i] end end end
  local guess = ybar
  for j, c in ipairs(cols) do
    if me[c.at] ~= "?" then guess = guess + slope[j] * (me[c.at] - mean[j]) end end
  return guess, cols, slope end

-- 3. as in step2, leave-one-out error picks the setting (here, the shrinkage)
local lambda, err = nil, math.huge
for _, l in ipairs{30, 100, 300, 1000} do
  local e = 0
  for _, r in ipairs(lab) do e = e + math.abs(fit(r, lab, l) - r[ovr.at]) end
  if e / #lab < err then lambda, err = l, e / #lab end end

print(("Which stat should each youngster work on? (%d labels spent)"):format(oracle.spent()))
print(("Typical error of the rating model: %.1f OVR points.\n"):format(err))
print("  row  OVR  work on               now  predicted rise  runner-up")

local json = {}
for _, n in ipairs(ids) do
  local me = tbl.rows[n + 1]
  -- here the youngster's own label helps fit his model
  local rows = ezr.copy(lab)
  local twin = ezr.copy(me)
  ezr.push(rows, twin)
  local _, cols, slope = fit(me, rows, lambda)
  local gains = {}
  for j, c in ipairs(cols) do
    local v = me[c.at]
    if v ~= "?" then
      ezr.push(gains, {name=c.name, now=v,
                       up=slope[j] * math.max(0, math.min(10, 99 - v))}) end end
  gains = ezr.keysort(gains, function(g) return -g.up end)
  local a, b = gains[1], gains[2]
  print(("%5d %4d  %-20s %4d  %14.1f  %s"):format(
    n, me[ovr.at], a.name, a.now, a.up, b.name))
  ezr.push(json, ('"%d": "%s"'):format(n, a.name)) end

print("\nRise = predicted OVR gain from up to 10 more points in that one stat.")
print("These come from patterns across similar players, not proof that training causes it.")
print('{"advice": {' .. table.concat(json, ", ") .. '}}')
