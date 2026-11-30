-- step2.lua: "Guess a player's overall rating from his stats"
--   1. turn each player's stats into position scores (keepers handled apart)
--   2. buy 50 labels, spread evenly over positions and ability levels
--   3. fit a small ridge model and guess OVR+ for the new players
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local NEW  = "../../../data/guess_reports.csv"
local BUDGET, GKS = 50, 6

local function load(file)
  local tbl = ezr.Tbl(ezr.csv(file))
  local players = {}
  for i, row in ipairs(tbl.rows) do
    local p = {}
    for at, name in ipairs(tbl.cols.names) do p[name] = tonumber(row[at]) end
    players[i] = p end
  return players, tbl end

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

local GK = {["GK Diving"]=21, ["GK Handling"]=21, ["GK Kicking"]=5,
            ["GK Positioning"]=21, ["GK Reflexes"]=21, Reactions=11}

local function weighted(p, weights)
  local s, n = 0, 0
  for name, w in pairs(weights) do
    if p[name] then s, n = s + w * p[name], n + w end end
  return n > 0 and s / n or 0 end

-- outfield players have poor defending of goal; keepers have weak ball skills
local function isKeeper(p)
  return (p["GK Diving"] or 0) > 40 and (p["GK Reflexes"] or 0) > 40
         and (p["Finishing"] or 0) < 35 and (p["Dribbling"] or 0) < 45
         and (p["Standing Tackle"] or 0) < 40
         and p["GK Diving"] % 1 == 0 end

local function describe(p)
  p.keeper = isKeeper(p)
  if p.keeper then
    p.score, p.role = weighted(p, GK), 0
  else
    p.score, p.role = -1, 1
    for k, r in ipairs(ROLES) do
      local s = weighted(p, r[2])
      if s > p.score then p.score, p.role = s, k end end end end

local train, tbl = load(FILE)
local test       = load(NEW)
for _, p in ipairs(train) do describe(p) end
for _, p in ipairs(test)  do describe(p) end

-- features, with a ridge penalty for each (small penalty = trusted more)
local STATS = {}
for _, c in ipairs(tbl.cols.x) do
  if not c.name:find"^GK " then STATS[#STATS+1] = c.name end end

local function features(p)
  local x, pen = {}, {}
  local function put(v, l) x[#x+1] = v; pen[#pen+1] = l end
  put(1, 1e-6)
  put((p.score - 65) / 10, 0.01)
  put(((p.Reactions or 65) - 65) / 10, 1)
  if p.keeper then return x, pen end
  put(((p.Composure or 65) - 65) / 10, 4)
  put(((p.score - 65) / 10)^2, 5)
  for k = 1, #ROLES do put(p.role == k and 1 or 0, 3) end
  for _, name in ipairs(STATS) do put(((p[name] or 60) - 60) / 10, 40) end
  return x, pen end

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

local function fit(rows)
  local _, pen = features(rows[1].p)
  local n, A, b = #pen, {}, {}
  for i = 1, n do
    A[i], b[i] = {}, 0
    for j = 1, n do A[i][j] = i == j and pen[i] or 0 end end
  for _, r in ipairs(rows) do
    local x = features(r.p)
    for i = 1, n do
      b[i] = b[i] + x[i] * r.y
      for j = 1, n do A[i][j] = A[i][j] + x[i] * x[j] end end end
  local w = solve(A, b)
  return function(p)
    local x, s = features(p), 0
    for i = 1, n do s = s + w[i] * x[i] end
    return s end end

-- choose whom to label: evenly spaced after sorting by position, then score
local keepers, others = {}, {}
for i, p in ipairs(train) do
  p.id = i
  table.insert(p.keeper and keepers or others, p) end

local function spread(list, k)
  list = ezr.keysort(list, function(p) return p.role * 1000 + p.score end)
  local out = {}
  k = math.min(k, #list)
  for j = 1, k do
    out[j] = list[math.floor((j - 0.5) * #list / k) + 1] end
  return out end

local function buy(list)
  local out = {}
  for _, p in ipairs(list) do
    out[#out+1] = {p = p, y = oracle.label(p.id - 1)["OVR+"]} end
  return out end

local nk = math.min(GKS, #keepers)
local gkRows  = buy(spread(keepers, nk))
local outRows = buy(spread(others, BUDGET - nk))

-- honest error estimate: leave one labelled player out at a time
local function loo(rows)
  local err = 0
  for i = 1, #rows do
    local rest = {}
    for j, r in ipairs(rows) do if j ~= i then rest[#rest+1] = r end end
    if #rest > 0 then
      err = err + math.abs(fit(rest)(rows[i].p) - rows[i].y) end end
  return err end

local models, total, count = {}, 0, 0
for key, rows in pairs{out = outRows, gk = gkRows} do
  if #rows > 0 then
    models[key] = fit(rows)
    total, count = total + loo(rows), count + #rows end end

print(("Labels bought: %d of %d (%d keepers, %d outfield)."):format(
  oracle.spent(), BUDGET, #gkRows, #outRows))
print(("Typical error on labelled players (leave-one-out): %.2f rating points.")
  :format(total / count))
print("\n row  position    guess")

local guesses = {}
for i, p in ipairs(test) do
  local model = p.keeper and models.gk or models.out
  local g = (model or models.out)(p)
  g = math.floor(math.max(40, math.min(99, g)) * 10 + 0.5) / 10
  guesses[i] = g
  print(("%4d  %-10s %6.1f"):format(
    i - 1, p.keeper and "keeper" or ROLES[p.role][1], g)) end

print('{"guesses": [' .. table.concat(guesses, ", ") .. ']}')
