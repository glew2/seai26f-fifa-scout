-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- The answer is the Pareto front: players for whom nobody (among those bought)
-- is both at least as good and at least as young, and better on one of the two.
-- 1. Buy 22 labels spread from weak to strong players (by a rough skill score).
-- 2. Ridge regression guesses OVR and age from the free columns.
-- 3. Buy the other 28 one at a time, each time taking the player expected to
--    push the trade-off list out the furthest, then refit.
-- 4. Report the front using bought (true) values only.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local SPREAD, BUDGET, LAMBDA = 22, 50, 6
local YOUNG, OLD = 15, 45
ezr.srand(ezr.the.seed)

---------------------------------------------------------------- data
local src = ezr.csv(FILE)
local names, players = src(), {}
for cells in src do
  local r = {id = #players}
  for j, name in ipairs(names) do
    if type(cells[j]) == "number" then r[name] = cells[j] end
  end
  players[#players+1] = r
end

local free = {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then free[#free+1] = n end
end

local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}

-- Outfield players carry non-integer (filled-in) goalkeeping values.
local function isKeeper(r)
  local seen = 0
  for _, n in ipairs(GK) do
    if r[n] then
      if r[n] % 1 ~= 0 then return false end
      seen = seen + 1
    end
  end
  if seen >= 2 then return true end
  return (r["Standing Tackle"] or 99) < 30 and (r["Finishing"] or 99) < 30
     and (r["Dribbling"] or 99) < 35
end

---------------------------------------------------------------- position scores
local function words(s)
  local t = {}
  for name, w in s:gmatch"([%a ]+)=(%d+)" do
    t[#t+1] = {(name:gsub("^%s+", "")), tonumber(w)}
  end
  return t
end

local OUT = {
  words"Positioning=13,Finishing=18,Shot Power=10,Long Shots=3,Volleys=2,Heading Accuracy=10,Short Passing=5,Dribbling=7,Ball Control=10,Reactions=8,Acceleration=4,Sprint Speed=5,Strength=5",
  words"Acceleration=7,Sprint Speed=6,Positioning=9,Finishing=10,Long Shots=4,Vision=6,Crossing=9,Short Passing=9,Dribbling=16,Agility=3,Ball Control=14,Reactions=7",
  words"Acceleration=4,Sprint Speed=3,Positioning=9,Finishing=7,Long Shots=5,Vision=14,Short Passing=16,Long Passing=4,Dribbling=13,Agility=3,Ball Control=15,Reactions=7",
  words"Vision=13,Short Passing=17,Long Passing=13,Dribbling=7,Ball Control=14,Reactions=8,Positioning=6,Long Shots=4,Stamina=6,Interceptions=5,Standing Tackle=5,Finishing=2",
  words"Interceptions=14,Def Awareness=9,Standing Tackle=12,Sliding Tackle=5,Short Passing=14,Long Passing=10,Ball Control=10,Reactions=7,Stamina=6,Strength=4,Aggression=5,Vision=4",
  words"Def Awareness=14,Standing Tackle=17,Sliding Tackle=10,Interceptions=13,Heading Accuracy=10,Strength=10,Aggression=7,Jumping=3,Short Passing=5,Ball Control=4,Reactions=5,Sprint Speed=2",
  words"Acceleration=5,Sprint Speed=7,Stamina=8,Reactions=8,Ball Control=7,Crossing=9,Short Passing=7,Interceptions=12,Heading Accuracy=4,Def Awareness=8,Standing Tackle=11,Sliding Tackle=14",
  words"Acceleration=7,Sprint Speed=6,Stamina=5,Dribbling=15,Ball Control=13,Positioning=8,Crossing=10,Short Passing=11,Long Passing=5,Reactions=7,Vision=7,Finishing=6"}
local KEEP = {
  words"GK Diving=21,GK Handling=21,GK Kicking=5,GK Positioning=21,GK Reflexes=21,Reactions=11"}

local function bestScore(r, roles)
  local best = 0
  for _, role in ipairs(roles) do
    local s, m = 0, 0
    for _, e in ipairs(role) do
      if r[e[1]] then s, m = s + r[e[1]] * e[2], m + e[2] end
    end
    if m > 0 then best = math.max(best, s / m) end
  end
  return best > 0 and best or 60
end

---------------------------------------------------------------- features
local stat = {}
for _, n in ipairs(free) do
  local s = ezr.Num(n)
  for _, r in ipairs(players) do if r[n] then s:add(r[n]) end end
  stat[n] = s
end

local isGKname = {}
for _, n in ipairs(GK) do isGKname[n] = true end

local able, X = {}, {}
for _, r in ipairs(players) do
  local keep = isKeeper(r)
  local best = bestScore(r, keep and KEEP or OUT)
  local x = {}
  for _, n in ipairs(free) do
    if not isGKname[n] then
      x[#x+1] = r[n] and (r[n] - stat[n].mu) / (stat[n]:div() + 1e-9) or 0
    end
  end
  x[#x+1] = (best - 65) / 2.5                       -- playing skill
  x[#x+1] = ((r["Reactions"] or best) - best) / 3   -- signs of experience
  x[#x+1] = ((r["Composure"] or best) - best) / 3
  x[#x+1] = keep and 3 or 0
  able[r], X[r] = best, x
end

---------------------------------------------------------------- labels
local got, bought = {}, {}
local function buy(r)
  got[r] = oracle.label(r.id)
  bought[#bought+1] = r
end

local ordered = ezr.keysort(players, function(r) return able[r] end)
for i = 1, SPREAD do
  local lo = math.floor((i - 1) * #ordered / SPREAD) + 1
  local hi = math.floor(i * #ordered / SPREAD)
  buy(ordered[ezr.rand(lo, hi)])
end

local floorOvr = 99
for _, r in ipairs(bought) do floorOvr = math.min(floorOvr, got[r]["OVR+"]) end

---------------------------------------------------------------- model
local function inverse(A)
  local n, M = #A, {}
  for i = 1, n do
    M[i] = {}
    for j = 1, n do
      M[i][j] = A[i][j]
      M[i][n+j] = i == j and 1 or 0
    end
  end
  for p = 1, n do
    local P = M[p]
    local piv = P[p]
    for c = p, 2*n do P[c] = P[c] / piv end
    for r = 1, n do
      local R = M[r]
      local m = R[p]
      if r ~= p and m ~= 0 then
        for c = p, 2*n do R[c] = R[c] - m * P[c] end
      end
    end
  end
  local out = {}
  for i = 1, n do
    out[i] = {}
    for j = 1, n do out[i][j] = M[i][n+j] end
  end
  return out
end

local function fit()
  local n, d = #bought, #X[bought[1]]
  local xbar = {}
  for k = 1, d do
    xbar[k] = 0
    for _, r in ipairs(bought) do xbar[k] = xbar[k] + X[r][k] / n end
  end
  local function centred(r)
    local z = {}
    for k = 1, d do z[k] = X[r][k] - xbar[k] end
    return z
  end
  local A, Z = {}, {}
  for i = 1, d do
    A[i] = {}
    for j = 1, d do A[i][j] = i == j and LAMBDA or 0 end
  end
  for m, r in ipairs(bought) do
    local z = centred(r)
    Z[m] = z
    for i = 1, d do
      for j = 1, d do A[i][j] = A[i][j] + z[i] * z[j] end
    end
  end
  local Ai = inverse(A)
  local function leverage(z)
    local h = 1 / n
    for i = 1, d do
      local row, s = Ai[i], 0
      for j = 1, d do s = s + row[j] * z[j] end
      h = h + z[i] * s
    end
    return h
  end
  local H = {}
  for m = 1, n do H[m] = leverage(Z[m]) end

  local function goal(name)
    local ybar = 0
    for _, r in ipairs(bought) do ybar = ybar + got[r][name] / n end
    local b, w = {}, {}
    for i = 1, d do
      b[i] = 0
      for m, r in ipairs(bought) do
        b[i] = b[i] + Z[m][i] * (got[r][name] - ybar)
      end
    end
    for i = 1, d do
      w[i] = 0
      for j = 1, d do w[i] = w[i] + Ai[i][j] * b[j] end
    end
    local function predict(z)
      local s = ybar
      for k = 1, d do s = s + w[k] * z[k] end
      return s
    end
    local err = 0   -- leave-one-out squared error
    for m, r in ipairs(bought) do
      local e = (got[r][name] - predict(Z[m])) / math.max(0.05, 1 - H[m])
      err = err + e * e / n
    end
    return predict, math.max(1, math.sqrt(err))
  end

  local ovr, ovrSd = goal("OVR+")
  local age, ageSd = goal("Age-")
  return {centred = centred, leverage = leverage,
          ovr = ovr, ovrSd = ovrSd, age = age, ageSd = ageSd}
end

---------------------------------------------------------------- whom to buy next
local NODES = {-2, -1, 0, 1, 2}
local WEIGHT = {0.054, 0.244, 0.404, 0.244, 0.054}

-- bar[a] = best OVR already bought at age a or younger
local function bars()
  local bar = {}
  for a = YOUNG, OLD do bar[a] = floorOvr end
  for _, r in ipairs(bought) do
    local o, a = got[r]["OVR+"], got[r]["Age-"]
    for k = math.max(YOUNG, a), OLD do bar[k] = math.max(bar[k], o) end
  end
  return bar
end

-- expected growth of the area covered by the trade-off list
local function promise(r, model, bar)
  local z = model.centred(r)
  local wide = math.sqrt(1 + math.max(0, model.leverage(z)))
  local o, a = model.ovr(z), model.age(z)
  local total = 0
  for i = 1, #NODES do
    local age = math.floor(a + NODES[i] * model.ageSd * wide + 0.5)
    age = math.max(16, math.min(OLD, age))
    for j = 1, #NODES do
      local ovr = math.min(95, o + NODES[j] * model.ovrSd * wide)
      local gain = 0
      for k = age, OLD do
        if ovr > bar[k] then gain = gain + ovr - bar[k] end
      end
      total = total + WEIGHT[i] * WEIGHT[j] * gain
    end
  end
  return total
end

while #bought < BUDGET do
  local model, bar = fit(), bars()
  local pick, top = nil, -1
  for _, r in ipairs(players) do
    if not got[r] then
      local v = promise(r, model, bar)
      if v > top then pick, top = r, v end
    end
  end
  if not pick then break end
  buy(pick)
end

---------------------------------------------------------------- the front
local function dominates(u, v)
  local uo, ua = got[u]["OVR+"], got[u]["Age-"]
  local vo, va = got[v]["OVR+"], got[v]["Age-"]
  return uo >= vo and ua <= va and (uo > vo or ua < va)
end

local front = {}
for _, r in ipairs(bought) do
  local beaten = false
  for _, other in ipairs(bought) do
    if dominates(other, r) then beaten = true; break end
  end
  if not beaten then front[#front+1] = r end
end
table.sort(front, function(u, v)
  if got[u]["Age-"] == got[v]["Age-"] then return u.id < v.id end
  return got[u]["Age-"] < got[v]["Age-"]
end)

---------------------------------------------------------------- report
print("Best trade-offs between how good a player is (OVR) and how young he is")
print(("Labels bought: %d of %d players."):format(oracle.spent(), #players))
print("Nobody we bought is both at least as young and at least as good as a")
print("player on this list (and better on one of the two).")
print("")
print("   row  age  OVR  type      compared with the line above")
local ids, last = {}, nil
for i, r in ipairs(front) do
  local o, a = got[r]["OVR+"], got[r]["Age-"]
  local note = "youngest end of the list"
  if last then
    local years, points = a - got[last]["Age-"], o - got[last]["OVR+"]
    note = years == 0 and "same age and rating"
           or ("%d year(s) older, %d OVR points better"):format(years, points)
  end
  print(("%6d %4d %4d  %-8s  %s"):format(
        r.id, a, o, isKeeper(r) and "keeper" or "outfield", note))
  ids[i], last = r.id, r
end
print("")
print("Read down the list: each step gives up some youth to gain rating.")
print("These are the best trade-offs among the bought players. Others were only")
print("screened by estimate, so a better player may still be hiding among them.")
print('{"front": [' .. table.concat(ids, ", ") .. ']}')
