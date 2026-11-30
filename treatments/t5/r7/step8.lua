-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- 1) Work out each player's position from the free columns: the typical
--    position profile on which he scores highest.
-- 2) Buy his rating, then ratings of the most similar players in the same
--    position (50 labels in all).
-- 3) For each position, start from typical stat weights and let the bought
--    ratings adjust them (ridge regression shrunk toward those weights).
-- 4) Advise the stat where a few more points should add the most rating.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA   = "../../../data/scout1000.csv"
local YOUTHS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local BUDGET = 50
local LAMBDA = 2000   -- how strongly we trust the typical weights
local STEP   = 5      -- points of improvement we compare

local src = ezr.csv(DATA)
local names, players = src(), {}
for r in src do
  local p = {id = #players}
  for j, n in ipairs(names) do p[n] = r[j] end
  players[#players + 1] = p
end
local function player(id) return players[id + 1] end

-- typical position weights (approximate, from football game ratings)
local ROLES = {
  {"ST", {Finishing=18, Positioning=13, ["Heading Accuracy"]=10,
    ["Shot Power"]=10, Reactions=8, ["Ball Control"]=10, Dribbling=7,
    ["Short Passing"]=5, Strength=5, Acceleration=4, ["Sprint Speed"]=5,
    ["Long Shots"]=3, Volleys=2}},
  {"Winger", {Dribbling=16, ["Ball Control"]=14, Crossing=9,
    ["Short Passing"]=9, Positioning=9, Finishing=10, Acceleration=7,
    ["Sprint Speed"]=6, Reactions=7, Vision=6, ["Long Shots"]=4, Agility=3}},
  {"CAM", {["Short Passing"]=16, ["Ball Control"]=15, Vision=14,
    Dribbling=13, Positioning=9, Reactions=7, Finishing=7, ["Long Shots"]=5,
    ["Long Passing"]=4, Acceleration=4, ["Sprint Speed"]=3, Agility=3}},
  {"CM", {["Short Passing"]=17, ["Ball Control"]=14, ["Long Passing"]=13,
    Vision=13, Reactions=8, Dribbling=7, Positioning=6, Stamina=6,
    Interceptions=5, ["Standing Tackle"]=5, ["Long Shots"]=4, Finishing=2}},
  {"CDM", {["Short Passing"]=14, Interceptions=14, ["Standing Tackle"]=12,
    ["Long Passing"]=10, ["Ball Control"]=10, ["Def Awareness"]=9,
    Reactions=7, Stamina=6, Aggression=5, ["Sliding Tackle"]=5,
    Strength=4, Vision=4}},
  {"Fullback", {["Sliding Tackle"]=14, Interceptions=12,
    ["Standing Tackle"]=11, Crossing=9, ["Def Awareness"]=8, Stamina=8,
    Reactions=8, ["Ball Control"]=7, ["Short Passing"]=7,
    ["Sprint Speed"]=7, Acceleration=5, ["Heading Accuracy"]=4}},
  {"CB", {["Standing Tackle"]=17, ["Def Awareness"]=14, Interceptions=13,
    ["Sliding Tackle"]=10, ["Heading Accuracy"]=10, Strength=10,
    Aggression=7, ["Short Passing"]=5, Reactions=5, ["Ball Control"]=4,
    Jumping=3, ["Sprint Speed"]=2}},
}
local KEEPER = {"GK", {["GK Diving"]=21, ["GK Handling"]=21,
  ["GK Reflexes"]=21, ["GK Positioning"]=21, Reactions=11, ["GK Kicking"]=5}}

-- detailed stats only: not goals, summary blends, or non-stat columns
local SKIP = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
  ["Weak foot"]=true, ["Skill moves"]=true}
local outStats, gkStats, mean = {}, {}, {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" and not SKIP[n] then
    if n:find"^GK" then gkStats[#gkStats + 1] = n
    else outStats[#outStats + 1] = n end
    local s = ezr.Num(n)
    for _, p in ipairs(players) do
      if type(p[n]) == "number" then s:add(p[n]) end
    end
    mean[n] = s.mu
  end
end
gkStats[#gkStats + 1] = "Reactions"

local function val(p, n)
  local v = p[n]
  if type(v) ~= "number" then return mean[n] end
  return v
end

-- typical weights, scaled to add up to 1
for _, role in ipairs(ROLES) do role.stats = outStats end
KEEPER.stats = gkStats
local every = ezr.slice(ROLES)
every[#every + 1] = KEEPER
for _, role in ipairs(every) do
  local total = 0
  for _, k in pairs(role[2]) do total = total + k end
  role.w0 = {}
  for _, n in ipairs(role.stats) do
    role.w0[n] = (role[2][n] or 0) / total
  end
end

local function profile(p, role)
  local s = 0
  for _, n in ipairs(role.stats) do s = s + role.w0[n] * val(p, n) end
  return s
end

for _, p in ipairs(players) do
  if p["GK Diving"] == p.PAC and p["GK Handling"] == p.SHO
     and p["GK Kicking"] == p.PAS then
    p.role = KEEPER
  else
    local top = -1
    for _, role in ipairs(ROLES) do
      local s = profile(p, role)
      if s > top then top, p.role = s, role end
    end
  end
end

-- buy labels: the youngsters, then their nearest same-position players
local bought = {}
local function buy(p)
  local got = oracle.label(p.id)
  p.ovr, p.age = got["OVR+"], got["Age-"]
  bought[p] = true
end

for _, id in ipairs(YOUTHS) do buy(player(id)) end

local function gap(a, b)
  local s = 0
  for _, n in ipairs(a.role.stats) do
    local d = val(a, n) - val(b, n)
    s = s + (a.role.w0[n] + 0.01) * d * d
  end
  return s
end

local near = {}
for _, id in ipairs(YOUTHS) do
  local y, same = player(id), {}
  for _, p in ipairs(players) do
    if p.role == y.role then same[#same + 1] = p end
  end
  near[id] = ezr.keysort(same, function(p) return gap(y, p) end)
end

local progress = true
while oracle.spent() < BUDGET and progress do
  progress = false
  for _, id in ipairs(YOUTHS) do
    if oracle.spent() < BUDGET then
      for _, p in ipairs(near[id]) do
        if not bought[p] then
          buy(p)
          progress = true
          break
        end
      end
    end
  end
end

-- solve A x = b (A symmetric positive definite)
local function solve(A, b)
  local n = #b
  for c = 1, n do
    for r = c + 1, n do
      local f = A[r][c] / A[c][c]
      for j = c, n do A[r][j] = A[r][j] - f * A[c][j] end
      b[r] = b[r] - f * b[c]
    end
  end
  local x = {}
  for r = n, 1, -1 do
    local s = b[r]
    for j = r + 1, n do s = s - A[r][j] * x[j] end
    x[r] = s / A[r][r]
  end
  return x
end

-- adjust a position's typical weights using its bought ratings
local function learn(role)
  local lab = {}
  for _, p in ipairs(players) do
    if bought[p] and p.role == role then lab[#lab + 1] = p end
  end
  local stats, m = role.stats, #lab
  local mx, me, e = {}, 0, {}
  for i, p in ipairs(lab) do
    e[i] = p.ovr - profile(p, role)
    me = me + e[i] / m
  end
  for j, n in ipairs(stats) do
    mx[j] = 0
    for _, p in ipairs(lab) do mx[j] = mx[j] + val(p, n) / m end
  end
  local A, b = {}, {}
  for i = 1, #stats do
    A[i], b[i] = {}, 0
    for j = 1, #stats do A[i][j] = i == j and LAMBDA or 0 end
  end
  for k, p in ipairs(lab) do
    local d = {}
    for j, n in ipairs(stats) do d[j] = val(p, n) - mx[j] end
    for i = 1, #stats do
      b[i] = b[i] + d[i] * (e[k] - me)
      for j = 1, #stats do A[i][j] = A[i][j] + d[i] * d[j] end
    end
  end
  local delta, w = solve(A, b), {}
  for j, n in ipairs(stats) do w[n] = math.max(0, role.w0[n] + delta[j]) end
  return w, m
end

print("Which one stat should each youngster work on to raise his rating most?")
print(("Labels bought: %d of %d players"):format(oracle.spent(), #players))
print("")
print(("gain = estimated rating points from +%d in that stat"):format(STEP))
print("")
print(("%4s %3s %3s %-8s  %-18s %3s %5s  %-18s %5s %4s"):format(
  "row", "age", "OVR", "position", "work on", "now", "gain",
  "second choice", "gain", "seen"))

local cache, json = {}, {}
for _, id in ipairs(YOUTHS) do
  local p = player(id)
  local role = p.role
  if not cache[role] then
    local w, m = learn(role)
    cache[role] = {w = w, m = m}
  end
  local w = cache[role].w
  local function gain(n)
    return w[n] * math.max(0, math.min(STEP, 99 - val(p, n)))
  end
  -- near-ties go to the weaker stat, which has more room to grow
  local order = ezr.keysort(role.stats, function(n)
    return -gain(n) * (1 + (99 - val(p, n)) / 500)
  end)
  local one, two = order[1], order[2]
  print(("%4d %3d %3d %-8s  %-18s %3d %5.2f  %-18s %5.2f %4d"):format(
    id, p.age, p.ovr, role[1], one, val(p, one), gain(one),
    two, gain(two), cache[role].m))
  json[#json + 1] = ('"%d": "%s"'):format(id, one)
end

print("")
print("seen = bought ratings in that position used to adjust the weights")
print("Caution: positions are inferred from stats, and with few ratings per")
print("position the advice leans on typical position weights. Close second")
print("choices are about as good. Gains are estimates and do not say how")
print("hard each stat is to train.")
print('{"advice": {' .. table.concat(json, ", ") .. '}}')
