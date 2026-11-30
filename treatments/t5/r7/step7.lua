-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- A player is on the trade-off list when nobody is at least as good AND at
-- least as young, while being better in one of the two.
-- 1) Buy 20 labels for typical players of 20 different groups.
-- 2) Guess OVR and age for everyone from the free columns (kernel ridge).
-- 3) Repeatedly buy the players most likely to improve the current list,
--    allowing for how uncertain the guesses are, then refit.
-- 4) The answer uses only real, bought labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA   = "../../../data/scout1000.csv"
local BUDGET = 50
local START  = 20
local BATCH  = 2
local YOUNG, OLD = 15, 45

ezr.srand(ezr.the.seed)

local src = ezr.csv(DATA)
local names, players = src(), {}
for r in src do
  local p = {id = #players}
  for j, n in ipairs(names) do p[n] = r[j] end
  players[#players + 1] = p
end

local xs, stat = {}, {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then
    xs[#xs + 1] = n
    local s = ezr.Num(n)
    for _, p in ipairs(players) do
      if type(p[n]) == "number" then s:add(p[n]) end
    end
    stat[n] = s
  end
end

local function val(p, n)
  local v = p[n]
  if type(v) ~= "number" then return stat[n].mu end
  return v
end

local function std(p, n)
  return (val(p, n) - stat[n].mu) / (stat[n]:div() + 1e-32)
end

-- position profiles (approximate weights from football game ratings)
local ROLES = {
  {Finishing=18, Positioning=13, ["Heading Accuracy"]=10, ["Shot Power"]=10,
   Reactions=8, ["Ball Control"]=10, Dribbling=7, ["Short Passing"]=5,
   Strength=5, Acceleration=4, ["Sprint Speed"]=5},
  {Dribbling=16, ["Ball Control"]=14, Crossing=9, ["Short Passing"]=9,
   Positioning=9, Finishing=10, Acceleration=7, ["Sprint Speed"]=6,
   Reactions=7, Vision=6},
  {["Short Passing"]=17, ["Ball Control"]=14, ["Long Passing"]=13, Vision=13,
   Reactions=8, Dribbling=7, Positioning=6, Stamina=6, Interceptions=5,
   ["Standing Tackle"]=5},
  {["Short Passing"]=14, Interceptions=14, ["Standing Tackle"]=12,
   ["Long Passing"]=10, ["Ball Control"]=10, ["Def Awareness"]=9,
   Reactions=7, Stamina=6, Aggression=5},
  {["Standing Tackle"]=11, ["Sliding Tackle"]=14, Interceptions=12,
   ["Def Awareness"]=8, Crossing=9, Stamina=8, Reactions=8,
   ["Ball Control"]=7, ["Short Passing"]=7, ["Sprint Speed"]=7},
  {["Def Awareness"]=14, ["Standing Tackle"]=17, ["Sliding Tackle"]=10,
   Interceptions=13, ["Heading Accuracy"]=10, Strength=10, Aggression=7,
   ["Short Passing"]=5, Reactions=5},
}
local KEEPER = {["GK Diving"]=21, ["GK Handling"]=21, ["GK Kicking"]=5,
  ["GK Reflexes"]=21, ["GK Positioning"]=21, Reactions=11}

local function profile(p, weights)
  local s, w = 0, 0
  for _, n in ipairs(xs) do
    local k = weights[n]
    if k then s, w = s + k * val(p, n), w + k end
  end
  return s / w
end

for _, p in ipairs(players) do
  local gk = p["GK Diving"] == p.PAC and p["GK Handling"] == p.SHO
         and p["GK Kicking"] == p.PAS
  if gk then
    p.base = profile(p, KEEPER)
  else
    p.base = 0
    for _, role in ipairs(ROLES) do
      p.base = math.max(p.base, profile(p, role))
    end
  end
  local z = {}
  for _, n in ipairs(xs) do
    z[#z + 1] = (n:find"^GK" and not gk) and 0 or std(p, n)
  end
  z[#z + 1] = gk and 4 or 0
  z[#z + 1] = (p.base - 65) / 4
  z[#z + 1] = std(p, "Reactions")
  p.z = z
end
local DIM = #players[1].z

local function dist2(a, b)
  local s, u, v = 0, a.z, b.z
  for j = 1, DIM do
    local d = u[j] - v[j]
    s = s + d * d
  end
  return s
end

local function medoids(k)
  local mids = ezr.some(players, k)
  for _ = 1, 8 do
    local groups = {}
    for c = 1, k do groups[c] = {} end
    for _, p in ipairs(players) do
      local best, at = math.huge, 1
      for c = 1, k do
        local d = dist2(p, mids[c])
        if d < best then best, at = d, c end
      end
      table.insert(groups[at], p)
    end
    for c = 1, k do
      local g = groups[c]
      if #g > 0 then
        local mean = {z = {}}
        for j = 1, DIM do
          local s = 0
          for _, p in ipairs(g) do s = s + p.z[j] end
          mean.z[j] = s / #g
        end
        local best = math.huge
        for _, p in ipairs(g) do
          local d = dist2(p, mean)
          if d < best then best, mids[c] = d, p end
        end
      end
    end
  end
  return mids
end

local lab, seen = {}, {}
local function buy(p)
  if not seen[p] and #lab < BUDGET then
    local got = oracle.label(p.id)
    p.ovr, p.age = got["OVR+"], got["Age-"]
    seen[p] = true
    lab[#lab + 1] = p
  end
end

local function invert(A)
  local n, I = #A, {}
  for i = 1, n do
    I[i] = {}
    for j = 1, n do I[i][j] = i == j and 1 or 0 end
  end
  for c = 1, n do
    local Ac, Ic = A[c], I[c]
    local piv = Ac[c]
    for j = 1, n do Ac[j], Ic[j] = Ac[j] / piv, Ic[j] / piv end
    for r = 1, n do
      if r ~= c then
        local Ar, Ir = A[r], I[r]
        local f = Ar[c]
        for j = 1, n do
          Ar[j] = Ar[j] - f * Ac[j]
          Ir[j] = Ir[j] - f * Ic[j]
        end
      end
    end
  end
  return I
end

local function kernel(a, b, width, linear)
  local dot, d2, u, v = 0, 0, a.z, b.z
  for j = 1, DIM do
    local x, y = u[j], v[j]
    dot = dot + x * y
    d2 = d2 + (x - y) * (x - y)
  end
  return math.exp(-d2 / (width * DIM)) + linear * dot / DIM
end

-- kernel ridge on what a straight line leaves over; settings picked by
-- leave-one-out error. Returns the guesser and its typical (rms) error
local function learn(key, useBase)
  local m, mx, my = #lab, 0, 0
  for _, p in ipairs(lab) do mx, my = mx + p.base / m, my + p[key] / m end
  local sxy, sxx = 0, 0
  for _, p in ipairs(lab) do
    sxy = sxy + (p.base - mx) * (p[key] - my)
    sxx = sxx + (p.base - mx) ^ 2
  end
  local slope = useBase and sxy / (sxx + 1e-32) or 0
  local function line(p) return my + slope * (p.base - mx) end
  local best
  for _, width in ipairs{1, 2, 4} do
    for _, linear in ipairs{0.3, 1} do
      local K = {}
      for i = 1, m do
        K[i] = {}
        for j = 1, m do K[i][j] = kernel(lab[i], lab[j], width, linear) end
      end
      for _, lambda in ipairs{0.1, 0.3, 1} do
        local A = {}
        for i = 1, m do
          A[i] = {}
          for j = 1, m do A[i][j] = K[i][j] + (i == j and lambda or 0) end
        end
        local inv = invert(A)
        local alpha, err = {}, 0
        for i = 1, m do
          local s = 0
          for j = 1, m do
            s = s + inv[i][j] * (lab[j][key] - line(lab[j]))
          end
          alpha[i] = s
          err = err + (s / inv[i][i]) ^ 2 / m
        end
        if not best or err < best.err then
          best = {err=err, alpha=alpha, width=width, linear=linear}
        end
      end
    end
  end
  return function(p)
    local s = line(p)
    for i = 1, m do
      s = s + best.alpha[i] * kernel(p, lab[i], best.width, best.linear)
    end
    return s
  end, math.sqrt(best.err)
end

-- chance that a standard normal value is below x
local function cdf(x)
  local t = 1 / (1 + 0.2316419 * math.abs(x))
  local tail = 0.3989423 * math.exp(-x * x / 2) * t *
    (0.3193815 + t * (-0.3565638 + t * (1.781478 +
     t * (-1.821256 + t * 1.330274))))
  if x >= 0 then return 1 - tail end
  return tail
end

-- best[t] = highest rating already found at age t or younger
local function staircase(points)
  local best = {}
  for t = YOUNG, OLD do
    local top = 45
    for _, q in ipairs(points) do
      if q.age <= t and q.ovr > top then top = q.ovr end
    end
    best[t] = top
  end
  return best
end

-- chance that a player with these guesses beats the current staircase
local function chance(g, best, so, sa)
  local total, below = 0, 0
  for t = YOUNG, OLD do
    local upto = t == OLD and 1 or cdf((t + 0.5 - g.age) / sa)
    local here = upto - below
    below = upto
    if here > 1e-6 then
      total = total + here * (1 - cdf((best[t] + 0.5 - g.ovr) / so))
    end
  end
  return total
end

for _, p in ipairs(medoids(START)) do buy(p) end
for _, p in ipairs(ezr.shuffle(players)) do
  if #lab < START then buy(p) end
end

local errO, errA
while #lab < BUDGET do
  local fo, so = learn("ovr", true)
  local fa, sa = learn("age", false)
  errO, errA = so, sa
  so, sa = math.max(1.5, so), math.max(1.5, sa)
  local guess, points = {}, {}
  for _, p in ipairs(players) do
    if not seen[p] then guess[p] = {ovr = fo(p), age = fa(p)} end
  end
  for _, p in ipairs(lab) do points[#points + 1] = p end
  local picks, taken = {}, {}
  for _ = 1, math.min(BATCH, BUDGET - #lab) do
    local best = staircase(points)
    local top, who = -1, nil
    for _, p in ipairs(players) do
      if guess[p] and not taken[p] then
        local c = chance(guess[p], best, so, sa)
        if c > top then top, who = c, p end
      end
    end
    if who then
      taken[who] = true
      picks[#picks + 1] = who
      -- assume the guess holds, so the next pick looks elsewhere
      points[#points + 1] = {ovr = guess[who].ovr,
        age = math.floor(guess[who].age + 0.5)}
    end
  end
  if #picks == 0 then break end
  for _, p in ipairs(picks) do buy(p) end
end

-- the trade-off list, from bought labels only
local front = {}
for _, p in ipairs(lab) do
  local beaten = false
  for _, q in ipairs(lab) do
    if q.ovr >= p.ovr and q.age <= p.age
       and (q.ovr > p.ovr or q.age < p.age) then
      beaten = true
      break
    end
  end
  if not beaten then front[#front + 1] = p end
end
table.sort(front, function(a, b)
  if a.age ~= b.age then return a.age < b.age end
  return a.id < b.id
end)

print("Best trade-offs between rating (higher) and age (younger)")
print(("Labels bought: %d of %d players"):format(oracle.spent(), #players))
print(("Typical guessing error while searching: OVR %.1f, age %.1f years")
  :format(errO or 0, errA or 0))
print("")
print("Nobody we checked is both as good and as young as a player listed here")
print("(and better in one of the two).")
print("")
print(("%5s %4s %4s  %s"):format("row", "age", "OVR",
  "compared with the next younger choice"))
local last
local json = {}
for k, p in ipairs(front) do
  local note = "youngest choice"
  if last then
    if p.age == last.age then
      note = "same age and rating"
    else
      note = ("%d more years buys %d more points"):format(
        p.age - last.age, p.ovr - last.ovr)
    end
  end
  print(("%5d %4d %4d  %s"):format(p.id, p.age, p.ovr, note))
  json[k] = p.id
  last = p
end
print("")
print("How to use it: pick the oldest age you can accept; the last player")
print("listed at or below that age is the best one found for you.")
print("Caution: only bought labels are compared. An unchecked player could")
print("beat someone on this list, so treat it as a strong shortlist.")
print('{"front": [' .. table.concat(json, ", ") .. ']}')
