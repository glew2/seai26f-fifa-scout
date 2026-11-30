-- step7.lua: "Show me the best trade-offs between rating and youth"
--   A player is on the best trade-off list when no other checked player is
--   at least as good AND at least as young, and strictly better in one.
--   1. buy 18 labels spread from weakest to strongest stats
--   2. repeatedly guess rating and age for everyone else, then buy the player
--      most likely to push the trade-off list forward (32 more labels)
--   3. report the players that no other checked player beats
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local BUDGET, WARM = 50, 18
local YOUNGEST, OLDEST = 15, 45

local tbl = ezr.Tbl(ezr.csv(FILE))
local N = #tbl.rows

-- approximate importance of each stat in each position
local ROLES = {
  {Finishing=18, Positioning=13, ["Shot Power"]=10, ["Heading Accuracy"]=10,
   ["Ball Control"]=10, Dribbling=7, Reactions=8, ["Short Passing"]=5},
  {Finishing=10, Dribbling=16, ["Ball Control"]=14, Crossing=9,
   ["Short Passing"]=9, Positioning=9, Acceleration=7, ["Sprint Speed"]=6,
   Vision=6, Reactions=7},
  {["Short Passing"]=17, ["Long Passing"]=13, Vision=13, ["Ball Control"]=14,
   Dribbling=7, Reactions=8, Interceptions=5, Positioning=6, Stamina=6},
  {["Short Passing"]=14, Interceptions=14, ["Standing Tackle"]=12,
   ["Def Awareness"]=9, ["Ball Control"]=10, ["Long Passing"]=10,
   Reactions=7, Stamina=6},
  {["Def Awareness"]=14, ["Standing Tackle"]=17, ["Sliding Tackle"]=10,
   ["Heading Accuracy"]=10, Strength=10, Interceptions=13, Aggression=7,
   Reactions=5},
  {["Sliding Tackle"]=14, ["Standing Tackle"]=11, Interceptions=12,
   ["Def Awareness"]=8, Crossing=9, Stamina=8, Reactions=8,
   ["Sprint Speed"]=7, ["Ball Control"]=7, ["Short Passing"]=7}}
local GK = {["GK Diving"]=21, ["GK Handling"]=21, ["GK Kicking"]=5,
            ["GK Positioning"]=21, ["GK Reflexes"]=21, Reactions=11}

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
  local p = {id = i}
  for at, name in ipairs(tbl.cols.names) do p[name] = tonumber(row[at]) end
  p.keeper = isKeeper(p)
  if p.keeper then p.score = weighted(p, GK)
  else
    p.score = 0
    for _, role in ipairs(ROLES) do
      p.score = math.max(p.score, weighted(p, role)) end end
  players[i] = p end

-- features and ridge penalties (small penalty = trusted more)
local STATS = {}
for _, c in ipairs(tbl.cols.x) do
  if not c.name:find"^GK " then
    STATS[#STATS+1] = {name = c.name, mu = c.mu, sd = c:div()} end end

local XO, XA, penO, penA = {}, {}, {}, {}
for i, p in ipairs(players) do
  local o, a = {}, {}
  local function put(x, pen, v, l) x[#x+1] = v; pen[#x] = l end
  local s = (p.score - 65) / 10
  put(o, penO, 1, 1e-6)
  put(o, penO, s, 0.05)
  put(o, penO, s * s, 3)
  put(o, penO, p.keeper and 1 or 0, 3)
  put(o, penO, ((p.Reactions or 65) - 65) / 10, 1)
  put(o, penO, p.keeper and 0 or ((p.Composure or 65) - 65) / 10, 3)
  put(a, penA, 1, 1e-6)
  put(a, penA, p.keeper and 1 or 0, 3)
  put(a, penA, s, 8)
  for _, c in ipairs(STATS) do
    local v = p[c.name]
    local z = (v and c.sd > 0) and (v - c.mu) / c.sd or 0
    put(o, penO, p.keeper and 0 or z, 40)
    put(a, penA, z, 20) end
  XO[i], XA[i] = o, a end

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

local labelled, order = {}, {}
local function buy(i)
  local got = oracle.label(i - 1) -- oracle counts data rows from 0
  labelled[i] = {ovr = got["OVR+"], age = got["Age-"]}
  order[#order+1] = i end

-- returns guesses for every player, plus the typical miss on labelled ones
local function model(X, pen, key)
  local n, A, b = #pen, {}, {}
  for i = 1, n do
    A[i], b[i] = {}, 0
    for j = 1, n do A[i][j] = i == j and pen[i] or 0 end end
  for _, r in ipairs(order) do
    local x, y = X[r], labelled[r][key]
    for i = 1, n do
      b[i] = b[i] + x[i] * y
      for j = 1, n do A[i][j] = A[i][j] + x[i] * x[j] end end end
  local w = solve(A, b)
  local guess, err = {}, 0
  for r = 1, N do
    local s = 0
    for j = 1, n do s = s + w[j] * X[r][j] end
    guess[r] = s end
  for _, r in ipairs(order) do
    err = err + (guess[r] - labelled[r][key])^2 end
  return guess, math.sqrt(err / #order) end

-- 1. warm start: evenly spaced over general ability
local byScore = ezr.keysort(players, function(p) return p.score end)
for k = 1, WARM do
  buy(byScore[math.floor((k - 0.5) * N / WARM) + 1].id) end

-- normal density and cumulative (logistic-free approximation)
local function pdf(z) return math.exp(-z * z / 2) / math.sqrt(2 * math.pi) end
local function cdf(z)
  local t = 1 / (1 + 0.2316419 * math.abs(z))
  local q = pdf(z) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
            + t * (-1.821255978 + t * 1.330274429))))
  return z >= 0 and 1 - q or q end

-- 2. buy whoever is expected to raise the trade-off line the most
while #order < BUDGET do
  local ovr, so = model(XO, penO, "ovr")
  local age, sa = model(XA, penA, "age")
  so, sa = math.max(2, 1.3 * so), math.max(2.5, 1.3 * sa)
  -- line[a] = best verified rating among players aged a or younger
  local floorOvr = math.huge
  for _, r in ipairs(order) do floorOvr = math.min(floorOvr, labelled[r].ovr) end
  local line = {}
  for a = YOUNGEST, OLDEST do
    line[a] = floorOvr
    for _, r in ipairs(order) do
      if labelled[r].age <= a then
        line[a] = math.max(line[a], labelled[r].ovr) end end end
  local pick, top = nil, -1
  for r = 1, N do
    if not labelled[r] then
      local gain = 0
      local mu = math.max(40, math.min(95, ovr[r]))
      local ma = math.max(17, math.min(40, age[r]))
      for a = YOUNGEST, OLDEST do
        local pa = cdf((a + 0.5 - ma) / sa) - cdf((a - 0.5 - ma) / sa)
        local z = (mu - line[a]) / so
        gain = gain + pa * so * (z * cdf(z) + pdf(z)) end
      if gain > top then pick, top = r, gain end end end
  buy(pick) end

-- 3. keep the checked players that nobody else beats on both goals
local front = {}
for _, r in ipairs(order) do
  local me, beaten = labelled[r], false
  for _, s in ipairs(order) do
    local it = labelled[s]
    if it.ovr >= me.ovr and it.age <= me.age
       and (it.ovr > me.ovr or it.age < me.age) then
      beaten = true end end
  if not beaten then front[#front+1] = r end end
front = ezr.keysort(front, function(r)
  return labelled[r].age * 1000 + r end)

print(("Players: %d. Labels bought: %d of %d."):format(N, oracle.spent(), BUDGET))
print("\nBest trade-offs found (youngest first; ratings and ages verified):")
print("  row  age  rating  compared with the step above")
local prev
for _, r in ipairs(front) do
  local g, note = labelled[r], "youngest option on the list"
  if prev then
    if g.age == prev.age then note = "same age and rating"
    else
      note = ("+%d rating for +%d years"):format(
        g.ovr - prev.ovr, g.age - prev.age) end end
  print(("%5d  %3d  %6d  %s"):format(r - 1, g.age, g.ovr, note))
  prev = g end

print("\nHow to read it: moving down the list buys a better player at the price of")
print("age. No checked player is both younger and better than anyone listed.")
print("Only the checked players are covered; an unchecked player could beat some.")

local rows = {}
for k, r in ipairs(front) do rows[k] = r - 1 end
print('{"front": [' .. table.concat(rows, ", ") .. ']}')
