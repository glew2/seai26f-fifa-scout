-- step2.lua: "Guess a player's overall rating from his stats"
-- 1) Score each player on typical position profiles (striker, ..., keeper);
--    the best profile score is a first rough guess of his rating.
-- 2) Buy 50 labels for players that are typical of 50 different groups.
-- 3) Fit a straight line on the rough guess, then correct what is left over
--    with kernel ridge regression (settings chosen by leave-one-out error).
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA   = "../../../data/scout1000.csv"
local NEW    = "../../../data/guess_reports.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

local function load(file)
  local src = ezr.csv(file)
  local names, rows = src(), {}
  for r in src do
    local p = {}
    for j, name in ipairs(names) do p[name] = r[j] end
    rows[#rows + 1] = p
  end
  return names, rows
end

local names, old = load(DATA)
local _, new = load(NEW)

local xs = {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then xs[#xs + 1] = n end
end

-- column means and spreads over the known players
local stat = {}
for _, n in ipairs(xs) do
  local s = ezr.Num(n)
  for _, p in ipairs(old) do s:add(p[n]) end
  stat[n] = s
end

local function val(p, n)
  local v = p[n]
  if type(v) ~= "number" then return stat[n].mu end
  return v
end

-- position profiles (approximate weights from football game ratings)
local ROLES = {
  {"ST", {Finishing=18, Positioning=13, ["Heading Accuracy"]=10,
    ["Shot Power"]=10, Reactions=8, ["Ball Control"]=10, Dribbling=7,
    ["Short Passing"]=5, Strength=5, Acceleration=4, ["Sprint Speed"]=5,
    ["Long Shots"]=3, Volleys=2}},
  {"Wing", {Dribbling=16, ["Ball Control"]=14, Crossing=9,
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
  {"Back", {["Standing Tackle"]=11, ["Sliding Tackle"]=14, Interceptions=12,
    ["Def Awareness"]=8, Crossing=9, Stamina=8, Reactions=8,
    ["Ball Control"]=7, ["Short Passing"]=7, ["Sprint Speed"]=7,
    Acceleration=5, ["Heading Accuracy"]=4}},
  {"CB", {["Def Awareness"]=14, ["Standing Tackle"]=17,
    ["Sliding Tackle"]=10, Interceptions=13, ["Heading Accuracy"]=10,
    Strength=10, Aggression=7, ["Short Passing"]=5, ["Ball Control"]=4,
    Jumping=3, Reactions=5, ["Sprint Speed"]=2}},
}
local KEEPER = {["GK Diving"]=21, ["GK Handling"]=21, ["GK Kicking"]=5,
  ["GK Reflexes"]=21, ["GK Positioning"]=21, Reactions=11}

local function score(p, weights)
  local s, w = 0, 0
  for n, k in pairs(weights) do s, w = s + k * val(p, n), w + k end
  return s / w
end

-- keepers repeat their GK stats in the six summary columns
local function isKeeper(p)
  return p["GK Diving"] == p.PAC and p["GK Handling"] == p.SHO
     and p["GK Kicking"] == p.PAS
end

local function describe(p)
  p.gk = isKeeper(p)
  local z = {}
  for _, n in ipairs(xs) do
    local v = (val(p, n) - stat[n].mu) / (stat[n]:div() + 1e-32)
    if n:find"^GK" and not p.gk then v = 0 end
    z[#z + 1] = v
  end
  if p.gk then
    p.base, p.role = score(p, KEEPER), "GK"
  else
    p.base = -1
    for _, role in ipairs(ROLES) do
      local s = score(p, role[2])
      if s > p.base then p.base, p.role = s, role[1] end
    end
  end
  for _, role in ipairs(ROLES) do
    z[#z + 1] = p.role == role[1] and 2 or 0
  end
  z[#z + 1] = p.gk and 4 or 0
  z[#z + 1] = (p.base - 65) / 4
  z[#z + 1] = (val(p, "Reactions") - stat.Reactions.mu) /
              (stat.Reactions:div() + 1e-32)
  p.z = z
end

for _, p in ipairs(old) do describe(p) end
for _, p in ipairs(new) do describe(p) end

local DIM = #old[1].z

local function dist2(a, b)
  local s, u, v = 0, a.z, b.z
  for j = 1, DIM do
    local d = u[j] - v[j]
    s = s + d * d
  end
  return s
end

-- choose whom to label: k-medoids over the free columns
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

local index = {}
for k, p in ipairs(old) do index[p] = k - 1 end

local lab, seen = {}, {}
local function buy(p)
  if not seen[p] and #lab < BUDGET then
    seen[p] = true
    p.ovr = oracle.label(index[p])["OVR+"]
    lab[#lab + 1] = p
  end
end
for _, p in ipairs(medoids(BUDGET)) do buy(p) end
for _, p in ipairs(ezr.shuffle(old)) do buy(p) end

-- straight line: rating = a + b * profile score
local m = #lab
local mx, my = 0, 0
for _, p in ipairs(lab) do mx, my = mx + p.base / m, my + p.ovr / m end
local sxy, sxx = 0, 0
for _, p in ipairs(lab) do
  sxy = sxy + (p.base - mx) * (p.ovr - my)
  sxx = sxx + (p.base - mx) ^ 2
end
local slope = sxy / (sxx + 1e-32)
local function line(p) return my + slope * (p.base - mx) end

local function kernel(a, b, width, linear)
  local dot, u, v = 0, a.z, b.z
  for j = 1, DIM do dot = dot + u[j] * v[j] end
  return math.exp(-dist2(a, b) / (width * DIM)) + linear * dot / DIM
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

-- pick kernel settings by leave-one-out error on the bought labels
local best
for _, width in ipairs{0.5, 1, 2, 4, 8} do
  for _, linear in ipairs{0.1, 0.3, 1, 3, 10} do
    local K = {}
    for i = 1, m do
      K[i] = {}
      for j = 1, m do K[i][j] = kernel(lab[i], lab[j], width, linear) end
    end
    for _, lambda in ipairs{0.03, 0.1, 0.3, 1, 3} do
      local A = {}
      for i = 1, m do
        A[i] = {}
        for j = 1, m do A[i][j] = K[i][j] + (i == j and lambda or 0) end
      end
      local inv = invert(A)
      local alpha, err = {}, 0
      for i = 1, m do
        local s = 0
        for j = 1, m do s = s + inv[i][j] * (lab[j].ovr - line(lab[j])) end
        alpha[i] = s
        err = err + math.abs(s / inv[i][i]) / m
      end
      if not best or err < best.err then
        best = {err=err, alpha=alpha, width=width,
                linear=linear, lambda=lambda}
      end
    end
  end
end

local function guess(p)
  local s = line(p)
  for i = 1, m do
    s = s + best.alpha[i] * kernel(p, lab[i], best.width, best.linear)
  end
  return math.max(40, math.min(99, s))
end

local out, mean = {}, 0
for k, p in ipairs(new) do
  local g = guess(p)
  out[k] = ("%.1f"):format(g)
  mean = mean + g / #new
end

print("Guessing overall rating (OVR) from a player's stats")
print(("Labels bought: %d of %d known players"):format(oracle.spent(), #old))
print(("Typical error (leave-one-out on bought labels): %.2f points"):format(
  best.err))
print("This error estimate is a little optimistic: settings were tuned on it.")
print(("New players guessed: %d, average guess %.1f"):format(#new, mean))
print("")
print(("%4s %6s %7s"):format("row", "role", "guess"))
for k = 1, math.min(15, #new) do
  print(("%4d %6s %7s"):format(k - 1, new[k].role, out[k]))
end
print("(first 15 shown; all guesses are in the JSON line below)")
print("")
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
