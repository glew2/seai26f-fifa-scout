-- step4.lua: "As new scouting reports come in, tell me right away
-- if each player is worth a closer look"
-- 1) Buy 50 labels from the known players: first typical players of 30
--    different groups, then the most promising ones by the current guess.
-- 2) Learn to guess OVR and age from the free columns (kernel ridge).
-- 3) Set the bar BEFORE any report arrives: the guessed score that only the
--    best 10% of known players reach.
-- 4) Read reports one at a time, and decide each against that fixed bar.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA    = "../../../data/scout1000.csv"
local STREAM  = "../../../data/stream_reports.csv"
local BUDGET  = 50
local DIVERSE = 30
local BATCH   = 5
local TOP     = 0.10

ezr.srand(ezr.the.seed)

local function record(names, r)
  local p = {}
  for j, n in ipairs(names) do p[n] = r[j] end
  return p
end

local src = ezr.csv(DATA)
local names, old = src(), {}
for r in src do old[#old + 1] = record(names, r) end

local xs, stat = {}, {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then
    xs[#xs + 1] = n
    local s = ezr.Num(n)
    for _, p in ipairs(old) do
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

local function score(p, weights)
  local s, w = 0, 0
  for _, n in ipairs(xs) do
    local k = weights[n]
    if k then s, w = s + k * val(p, n), w + k end
  end
  return s / w
end

local function describe(p)
  local gk = p["GK Diving"] == p.PAC and p["GK Handling"] == p.SHO
         and p["GK Kicking"] == p.PAS
  if gk then
    p.base = score(p, KEEPER)
  else
    p.base = 0
    for _, role in ipairs(ROLES) do p.base = math.max(p.base, score(p, role)) end
  end
  local z = {}
  for _, n in ipairs(xs) do
    z[#z + 1] = (n:find"^GK" and not gk) and 0 or std(p, n)
  end
  z[#z + 1] = gk and 4 or 0
  z[#z + 1] = (p.base - 65) / 4
  z[#z + 1] = std(p, "Reactions")
  p.z = z
  return p
end

for k, p in ipairs(old) do describe(p); p.id = k - 1 end
local DIM = #old[1].z

local function dist2(a, b)
  local s, u, v = 0, a.z, b.z
  for j = 1, DIM do
    local d = u[j] - v[j]
    s = s + d * d
  end
  return s
end

local function medoids(k)
  local mids = ezr.some(old, k)
  for _ = 1, 8 do
    local groups = {}
    for c = 1, k do groups[c] = {} end
    for _, p in ipairs(old) do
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
    seen[p] = true
    local got = oracle.label(p.id)
    p.ovr, p.age = got["OVR+"], got["Age-"]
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
    local piv = A[c][c]
    for j = 1, n do A[c][j], I[c][j] = A[c][j] / piv, I[c][j] / piv end
    for r = 1, n do
      if r ~= c then
        local f = A[r][c]
        for j = 1, n do
          A[r][j] = A[r][j] - f * A[c][j]
          I[r][j] = I[r][j] - f * I[c][j]
        end
      end
    end
  end
  return I
end

local function kernel(a, b, width, linear)
  local dot, u, v = 0, a.z, b.z
  for j = 1, DIM do dot = dot + u[j] * v[j] end
  return math.exp(-dist2(a, b) / (width * DIM)) + linear * dot / DIM
end

-- kernel ridge on what a straight line leaves over; settings picked by
-- leave-one-out error. useBase: the line uses the position-profile score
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
  for _, width in ipairs{0.5, 1, 2, 4, 8} do
    for _, linear in ipairs{0.1, 0.3, 1, 3} do
      local K = {}
      for i = 1, m do
        K[i] = {}
        for j = 1, m do K[i][j] = kernel(lab[i], lab[j], width, linear) end
      end
      for _, lambda in ipairs{0.1, 0.3, 1, 3} do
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
          err = err + math.abs(s / inv[i][i]) / m
        end
        if not best or err < best.err then
          best = {err=err, alpha=alpha, width=width, linear=linear}
        end
      end
    end
  end
  local train = ezr.slice(lab)
  return function(p)
    local s = line(p)
    for i = 1, #train do
      s = s + best.alpha[i] * kernel(p, train[i], best.width, best.linear)
    end
    return s
  end, best.err
end

-- guess everyone, and measure how close each guess is to "high OVR, young"
local function model()
  local fo, eo = learn("ovr", true)
  local fa, ea = learn("age", false)
  local no, na = ezr.Num("OVR+"), ezr.Num("Age-")
  local guess = {}
  for _, p in ipairs(old) do
    local o, a = fo(p), fa(p)
    guess[p] = {o, a}
    no:add(o)
    na:add(a)
  end
  local function judge(o, a)
    local u = math.abs(no:norm(o) - no.heaven)
    local v = math.abs(na:norm(a) - na.heaven)
    return math.sqrt((u * u + v * v) / 2)
  end
  local d = {}
  for _, p in ipairs(old) do d[p] = judge(guess[p][1], guess[p][2]) end
  return {d=d, eo=eo, ea=ea, judge=judge, ovr=fo, age=fa}
end

for _, p in ipairs(medoids(DIVERSE)) do buy(p) end
for _, p in ipairs(ezr.shuffle(old)) do
  if #lab < DIVERSE then buy(p) end
end

while #lab < BUDGET do
  local now = model()
  local todo = {}
  for _, p in ipairs(old) do
    if not seen[p] then todo[#todo + 1] = p end
  end
  todo = ezr.keysort(todo, function(p) return now.d[p] end)
  for k = 1, math.min(BATCH, #todo) do buy(todo[k]) end
end

local final = model()
local all = {}
for _, p in ipairs(old) do all[#all + 1] = final.d[p] end
table.sort(all)
local bar = all[math.max(1, math.floor(TOP * #all))]

print("Which new reports are worth a closer look? (good AND young)")
print(("Labels bought: %d of %d known players"):format(oracle.spent(), #old))
print(("Typical guessing error: OVR %.1f points, age %.1f years"):format(
  final.eo, final.ea))
print(("Bar: score %.3f or lower (0 is ideal), reached by the best %d%%")
  :format(bar, TOP * 100))
print("of known players by the same kind of guess. The bar never moves.")
print("")
print(("%4s %9s %9s %6s  %s"):format(
  "row", "est. OVR", "est. age", "score", "decision"))

local stream = ezr.csv(STREAM)
local heads = stream()
local flagged, count = {}, 0
for r in stream do
  local p = describe(record(heads, r))
  local o, a = final.ovr(p), final.age(p)
  local d = final.judge(o, a)
  local yes = d <= bar
  if yes then flagged[#flagged + 1] = count end
  print(("%4d %9.1f %9.1f %6.3f  %s"):format(
    count, o, a, d, yes and "LOOK CLOSER" or "pass"))
  io.stdout:flush()
  count = count + 1
end

print("")
print(("Flagged %d of %d reports."):format(#flagged, count))
print("Caution: these are estimates, not known ratings or ages. Age is hard")
print("to read from skills, so check borderline players yourself.")
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
