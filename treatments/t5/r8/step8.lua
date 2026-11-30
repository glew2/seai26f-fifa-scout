-- step8.lua: "Which one stat should this youngster work on to raise his rating?"
--   1. find each player's position from his stats (keepers handled apart)
--   2. buy 50 OVR+ labels: the 10 youngsters, then their most similar peers
--   3. per position, learn how much each stat counts: start from football
--      knowledge and let the bought ratings correct it
--   4. advise the stat with the biggest expected gain
--      (how much it counts x how many points he can realistically add)
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local YOUNG = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local BUDGET, LAMBDA, TRIALS = 50, 2000, 200

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))

-- approximate importance of each stat in each position
local ROLES = {
  {"striker", {Finishing=18, Positioning=13, ["Shot Power"]=10,
    ["Heading Accuracy"]=10, ["Ball Control"]=10, Dribbling=7, Reactions=8,
    ["Short Passing"]=5, ["Long Shots"]=3, Volleys=2, Strength=5,
    ["Sprint Speed"]=5, Acceleration=4}},
  {"winger", {Finishing=10, Dribbling=16, ["Ball Control"]=14, Crossing=9,
    ["Short Passing"]=9, Positioning=9, Acceleration=7, ["Sprint Speed"]=6,
    Agility=3, Vision=6, Reactions=7, ["Long Shots"]=4}},
  {"playmaker", {["Short Passing"]=16, ["Ball Control"]=15, Vision=14,
    Dribbling=13, Positioning=9, Reactions=7, Finishing=7, ["Long Shots"]=5,
    Acceleration=4, Agility=3, ["Sprint Speed"]=3, ["Long Passing"]=4}},
  {"midfield", {["Short Passing"]=17, ["Long Passing"]=13, Vision=13,
    ["Ball Control"]=14, Dribbling=7, Reactions=8, Interceptions=5,
    Positioning=6, Stamina=6, ["Standing Tackle"]=5, ["Long Shots"]=4,
    Finishing=2}},
  {"holding", {["Short Passing"]=14, Interceptions=14, ["Standing Tackle"]=12,
    ["Def Awareness"]=9, ["Ball Control"]=10, ["Long Passing"]=10,
    Reactions=7, Stamina=6, ["Sliding Tackle"]=5, Strength=4, Aggression=5,
    Vision=4}},
  {"centreback", {["Def Awareness"]=14, ["Standing Tackle"]=17,
    ["Sliding Tackle"]=10, ["Heading Accuracy"]=10, Strength=10,
    Interceptions=13, Aggression=7, Reactions=5, ["Short Passing"]=5,
    ["Ball Control"]=4, Jumping=3, ["Sprint Speed"]=2}},
  {"fullback", {["Sliding Tackle"]=14, ["Standing Tackle"]=11,
    Interceptions=12, ["Def Awareness"]=8, Crossing=9, Stamina=8, Reactions=8,
    ["Sprint Speed"]=7, Acceleration=5, ["Ball Control"]=7,
    ["Short Passing"]=7, ["Heading Accuracy"]=4}}}

local GK = {"keeper", {["GK Diving"]=21, ["GK Handling"]=21, ["GK Kicking"]=5,
  ["GK Positioning"]=21, ["GK Reflexes"]=21, Reactions=11}}

-- detailed stats only: summary columns (PAC, ...) cannot be trained directly
local SKIP = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
              ["Weak foot"]=true, ["Skill moves"]=true}
local OUTSTATS, GKSTATS = {}, {}
for _, c in ipairs(tbl.cols.x) do
  if c.name:find"^GK " then GKSTATS[#GKSTATS+1] = c.name
  elseif not SKIP[c.name] then OUTSTATS[#OUTSTATS+1] = c.name end end
GKSTATS[#GKSTATS+1] = "Reactions"

local function weighted(p, weights)
  local s, n = 0, 0
  for name, w in pairs(weights) do
    if p[name] then s, n = s + w * p[name], n + w end end
  return n > 0 and s / n or 0 end

local function isKeeper(p)
  local function v(name) return p[name] or 0 end
  return v("GK Diving") > 40 and v("GK Reflexes") > 40
     and v("Finishing") < 35 and v("Dribbling") < 45
     and v("Standing Tackle") < 40 and v("GK Diving") % 1 == 0 end

local players = {}
for i, row in ipairs(tbl.rows) do
  local p = {id = i - 1, row = row}
  for at, name in ipairs(tbl.cols.names) do p[name] = tonumber(row[at]) end
  if isKeeper(p) then p.role = GK
  else
    local top = -1
    for _, r in ipairs(ROLES) do
      local s = weighted(p, r[2])
      if s > top then p.role, top = r, s end end end
  players[i] = p end

-- 2. buy labels
local ovr, order = {}, {}
local function buy(p)
  ovr[p.id] = oracle.label(p.id)["OVR+"]
  order[#order+1] = p end

local peers = {}
for k, id in ipairs(YOUNG) do
  local me = players[id + 1]
  buy(me)
  local same = {}
  for _, p in ipairs(players) do
    if p.role == me.role then same[#same+1] = p end end
  peers[k] = ezr.keysort(same, function(p) return tbl:distx(me.row, p.row) end)
end

local moved = true
while #order < BUDGET and moved do
  moved = false
  for k = 1, #YOUNG do
    if #order < BUDGET then
      for _, p in ipairs(peers[k]) do
        if not ovr[p.id] then
          buy(p); moved = true; break end end end end end

-- 3. learn stat weights per position
local function solve(A, b)
  local n = #b
  for i = 1, n do
    for k = i+1, n do
      local f = A[k][i] / A[i][i]
      for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
      b[k] = b[k] - f * b[i] end end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i+1, n do s = s - A[i][j] * w[j] end
    w[i] = s / A[i][i] end
  return w end

local function statsFor(role) return role == GK and GKSTATS or OUTSTATS end

local function prior(role)
  local total, out = 0, {}
  for _, w in pairs(role[2]) do total = total + w end
  for j, name in ipairs(statsFor(role)) do
    out[j] = (role[2][name] or 0) / total end
  return out end

-- ridge on what the prior gets wrong, so weights shrink toward the prior
local function fit(role, rows)
  local stats, w0 = statsFor(role), prior(role)
  local n = #stats + 1
  local A, b = {}, {}
  for i = 1, n do
    A[i], b[i] = {}, 0
    for j = 1, n do A[i][j] = 0 end
    A[i][i] = i == 1 and 1e-6 or LAMBDA end
  for _, p in ipairs(rows) do
    local x, miss = {1}, ovr[p.id]
    for j, name in ipairs(stats) do
      local v = p[name] or 60
      x[j+1] = v - 60
      miss = miss - w0[j] * v end
    for i = 1, n do
      b[i] = b[i] + x[i] * miss
      for j = 1, n do A[i][j] = A[i][j] + x[i] * x[j] end end end
  local d = solve(A, b)
  local out = {}
  for j = 1, #stats do out[j] = math.max(0, w0[j] + d[j+1]) end
  return out end

local function labelledIn(role)
  local out = {}
  for _, p in ipairs(order) do
    if p.role == role then out[#out+1] = p end end
  return out end

-- 4. advice: weaker stats leave more room to improve
local function room(v) return math.max(0, math.min(99 - v, 3 + 0.1 * (99 - v))) end

local function options(p, w)
  local out = {}
  for j, name in ipairs(statsFor(p.role)) do
    local v = p[name]
    if v then
      out[#out+1] = {name = name, now = v, w = w[j], gain = w[j] * room(v)} end end
  return ezr.keysort(out, function(o) return -o.gain end) end

local models, boots = {}, {}
for _, id in ipairs(YOUNG) do
  local role = players[id + 1].role
  if not models[role] then
    local rows = labelledIn(role)
    models[role] = fit(role, rows)
    boots[role] = {}
    for t = 1, TRIALS do
      local again = {}
      for k = 1, #rows do again[k] = rows[ezr.rand(#rows)] end
      boots[role][t] = fit(role, again) end end end

print(("Players: %d. Ratings bought: %d of %d."):format(
  #tbl.rows, oracle.spent(), BUDGET))
print("\nFor each youngster: the three most rewarding stats to work on.")
print("gain = expected rating points from a realistic improvement in that stat.")

local json = {}
for _, id in ipairs(YOUNG) do
  local p = players[id + 1]
  local best = options(p, models[p.role])
  local agree = 0
  for t = 1, TRIALS do
    if options(p, boots[p.role][t])[1].name == best[1].name then
      agree = agree + 1 end end
  print(("\nRow %d (%s, rating %d, %d peers of this position checked)"):format(
    id, p.role[1], ovr[id], #labelledIn(p.role) - 1))
  for k = 1, 3 do
    local o = best[k]
    print(("  %d. %-18s now %3d  add %4.1f points  rating gain %+.2f"):format(
      k, o.name, o.now, room(o.now), o.gain)) end
  print(("  Work on: %s (stays first in %.0f%% of resamples)"):format(
    best[1].name, 100 * agree / TRIALS))
  json[#json+1] = ('"%d": "%s"'):format(id, best[1].name) end

print("\nCaution: positions are inferred from stats, and the weights rest on football")
print("knowledge adjusted by a small sample. The size of the improvement is an")
print("assumption (more for weak stats). Close gains are effectively ties.")

print('{"advice": {' .. table.concat(json, ", ") .. '}}')
