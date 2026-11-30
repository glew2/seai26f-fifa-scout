-- step8.lua: "Which one stat should this youngster work on to raise
-- his rating the most?"
-- 1. Find each youngster's best position from football-knowledge weights.
-- 2. Buy at most 50 labels: the youngsters, then other players who play the
--    same positions, spread from weak to strong.
-- 3. For each position, learn how much each stat counts towards OVR, starting
--    from the football weights and correcting them with the bought labels.
-- 4. Advise the stat where +5 points (never past 99) adds the most OVR.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local YOUNGSTERS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local BUDGET, STEP, TOP = 50, 5, 99
local LAMBDA_SCALE, LAMBDA_STAT = 180, 2500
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

---------------------------------------------------------------- positions
local function role(label, s)
  local t, total = {label = label, stats = {}}, 0
  for name, w in s:gmatch"([%a ]+)=(%d+)" do
    t.stats[#t.stats+1] = {name = (name:gsub("^%s+", "")), w = tonumber(w)}
    total = total + tonumber(w)
  end
  for _, e in ipairs(t.stats) do e.w = e.w / total end
  return t
end

local OUT = {
  role("striker", "Positioning=13,Finishing=18,Shot Power=10,Long Shots=3,Volleys=2,Heading Accuracy=10,Short Passing=5,Dribbling=7,Ball Control=10,Reactions=8,Acceleration=4,Sprint Speed=5,Strength=5"),
  role("winger", "Acceleration=7,Sprint Speed=6,Positioning=9,Finishing=10,Long Shots=4,Vision=6,Crossing=9,Short Passing=9,Dribbling=16,Agility=3,Ball Control=14,Reactions=7"),
  role("att. mid", "Acceleration=4,Sprint Speed=3,Positioning=9,Finishing=7,Long Shots=5,Vision=14,Short Passing=16,Long Passing=4,Dribbling=13,Agility=3,Ball Control=15,Reactions=7"),
  role("cen. mid", "Vision=13,Short Passing=17,Long Passing=13,Dribbling=7,Ball Control=14,Reactions=8,Positioning=6,Long Shots=4,Stamina=6,Interceptions=5,Standing Tackle=5,Finishing=2"),
  role("def. mid", "Interceptions=14,Def Awareness=9,Standing Tackle=12,Sliding Tackle=5,Short Passing=14,Long Passing=10,Ball Control=10,Reactions=7,Stamina=6,Strength=4,Aggression=5,Vision=4"),
  role("cen. back", "Def Awareness=14,Standing Tackle=17,Sliding Tackle=10,Interceptions=13,Heading Accuracy=10,Strength=10,Aggression=7,Jumping=3,Short Passing=5,Ball Control=4,Reactions=5,Sprint Speed=2"),
  role("full back", "Acceleration=5,Sprint Speed=7,Stamina=8,Reactions=8,Ball Control=7,Crossing=9,Short Passing=7,Interceptions=12,Heading Accuracy=4,Def Awareness=8,Standing Tackle=11,Sliding Tackle=14"),
  role("wide mid", "Acceleration=7,Sprint Speed=6,Stamina=5,Dribbling=15,Ball Control=13,Positioning=8,Crossing=10,Short Passing=11,Long Passing=5,Reactions=7,Vision=7,Finishing=6")}
local KEEPER = role("keeper",
  "GK Diving=21,GK Handling=21,GK Kicking=5,GK Positioning=21,GK Reflexes=21,Reactions=11")

-- weighted skill in one position; missing stats are left out
local function score(r, p)
  local s, m = 0, 0
  for _, e in ipairs(p.stats) do
    if r[e.name] then s, m = s + r[e.name] * e.w, m + e.w end
  end
  return m > 0 and s / m or 0
end

local position, able, members = {}, {}, {}
for _, r in ipairs(players) do
  local best, top = KEEPER, score(r, KEEPER)
  if not isKeeper(r) then
    top = -1
    for _, p in ipairs(OUT) do
      local s = score(r, p)
      if s > top then best, top = p, s end
    end
  end
  position[r], able[r] = best, top
  members[best] = members[best] or {}
  table.insert(members[best], r)
end

---------------------------------------------------------------- buy labels
local got, spent = {}, 0
local function buy(r)
  if not got[r] and spent < BUDGET then
    got[r] = oracle.label(r.id)["OVR+"]
    spent = spent + 1
  end
end

local isYoung, wanted, order = {}, {}, {}
for _, id in ipairs(YOUNGSTERS) do
  local r = players[id + 1]
  local p = position[r]
  isYoung[r] = true
  if not wanted[p] then wanted[p] = 0; order[#order+1] = p end
  wanted[p] = wanted[p] + 1
  buy(r)
end

local others, quota = {}, {}
for _, p in ipairs(order) do
  others[p], quota[p] = {}, 0
  for _, r in ipairs(members[p]) do
    if not isYoung[r] then table.insert(others[p], r) end
  end
end

-- share the remaining labels: more for positions with more youngsters
for _ = 1, BUDGET - spent do
  local pick, top = nil, 0
  for _, p in ipairs(order) do
    local v = math.sqrt(wanted[p]) / (quota[p] + 1)
    if quota[p] < #others[p] and v > top then pick, top = p, v end
  end
  if not pick then break end
  quota[pick] = quota[pick] + 1
end

for _, p in ipairs(order) do
  local sorted = ezr.keysort(others[p], function(r) return able[r] end)
  for i = 1, quota[p] do
    local lo = math.floor((i - 1) * #sorted / quota[p]) + 1
    local hi = math.floor(i * #sorted / quota[p])
    buy(sorted[ezr.rand(lo, hi)])
  end
end

---------------------------------------------------------------- learn weights
local function solve(A, b)
  local n = #b
  for p = 1, n do
    for r = p + 1, n do
      local m = A[r][p] / A[p][p]
      for c = p, n do A[r][c] = A[r][c] - m * A[p][c] end
      b[r] = b[r] - m * b[p]
    end
  end
  local w = {}
  for r = n, 1, -1 do
    local s = b[r]
    for c = r + 1, n do s = s - A[r][c] * w[c] end
    w[r] = s / A[r][r]
  end
  return w
end

-- OVR - skill = constant + beta*skill + sum delta_k*(stat_k - skill),
-- with beta and delta pulled towards zero (the football weights).
local function learn(p)
  local rows = {}
  for _, r in ipairs(members[p]) do
    if got[r] then rows[#rows+1] = r end
  end
  local n, d = #rows, #p.stats + 1
  local Z, y, zbar, ybar = {}, {}, {}, 0
  for k = 1, d do zbar[k] = 0 end
  for i, r in ipairs(rows) do
    local s = score(r, p)
    local z = {s}
    for k, e in ipairs(p.stats) do z[k+1] = (r[e.name] or s) - s end
    Z[i], y[i] = z, got[r] - s
    ybar = ybar + y[i] / n
    for k = 1, d do zbar[k] = zbar[k] + z[k] / n end
  end
  local A, b = {}, {}
  for j = 1, d do
    A[j], b[j] = {}, 0
    for k = 1, d do
      A[j][k] = j == k and (j == 1 and LAMBDA_SCALE or LAMBDA_STAT) or 0
    end
  end
  for i = 1, n do
    for j = 1, d do
      local zj = Z[i][j] - zbar[j]
      b[j] = b[j] + zj * (y[i] - ybar)
      for k = 1, d do A[j][k] = A[j][k] + zj * (Z[i][k] - zbar[k]) end
    end
  end
  local c = solve(A, b)
  local moved = 0
  for k = 2, d do moved = moved + c[k] end
  local weight = {}
  for k, e in ipairs(p.stats) do
    weight[k] = math.max(0, e.w * (1 + c[1] - moved) + c[k+1])
  end
  return weight, n
end

---------------------------------------------------------------- report
print("Which one stat should each youngster work on to raise his rating most?")
print(("Labels bought: %d of %d players."):format(oracle.spent(), #players))
print(("Gain = estimated OVR points from +%d in that stat (capped at %d)."):format(
      STEP, TOP))
print("")
print("   row  position    OVR  work on (now, gain)           next best")

local learned, advice = {}, {}
for _, id in ipairs(YOUNGSTERS) do
  local r = players[id + 1]
  local p = position[r]
  learned[p] = learned[p] or learn(p)
  local options = {}
  for k, e in ipairs(p.stats) do
    local now = r[e.name]
    if now then
      options[#options+1] = {name = e.name, now = now, at = k,
        gain = learned[p][k] * math.max(0, math.min(STEP, TOP - now))}
    end
  end
  table.sort(options, function(u, v)
    if u.gain ~= v.gain then return u.gain > v.gain end
    if u.now ~= v.now then return u.now < v.now end
    return u.at < v.at
  end)
  local one, two = options[1], options[2]
  print(("%6d  %-10s %4d  %-18s (%2d, +%.2f)   %s (+%.2f)"):format(
        id, p.label, got[r], one.name, one.now, one.gain, two.name, two.gain))
  advice[#advice+1] = ('"%d": "%s"'):format(id, one.name)
end

print("")
print("These are estimates from a small sample: close calls between the first and")
print("next best stat should be left to the coach. The gains assume the other stats")
print("stay as they are, and do not say how hard each stat is to improve.")
print('{"advice": {' .. table.concat(advice, ", ") .. '}}')
