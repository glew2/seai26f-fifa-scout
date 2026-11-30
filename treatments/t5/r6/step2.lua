-- step2.lua: "Guess a player's overall rating from his stats"
-- 1. Choose 50 players who are typical of different kinds of player
--    (k-means on the free columns), and buy only their labels.
-- 2. Keepers and outfield players get separate models. Each starts from a
--    "best position score" (weighted skills, from football knowledge) and
--    lets kernel ridge regression learn the corrections.
-- 3. Model settings are chosen by leave-one-out error on the bought labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local POOL  = "../../../data/scout1000.csv"
local NEW   = "../../../data/guess_reports.csv"
local BUDGET, KEEPERS = 50, 7
ezr.srand(ezr.the.seed)

---------------------------------------------------------------- data
local function read(file)
  local src = ezr.csv(file)
  local names, rows = src(), {}
  for cells in src do
    local r = {}
    for j, name in ipairs(names) do
      if type(cells[j]) == "number" then r[name] = cells[j] end
    end
    rows[#rows+1] = r
  end
  return names, rows
end

local names, pool = read(POOL)
local _, new = read(NEW)

local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local free = {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then free[#free+1] = n end
end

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

local mu, sd = {}, {}
for _, n in ipairs(free) do
  local s = ezr.Num(n)
  for _, r in ipairs(pool) do if r[n] then s:add(r[n]) end end
  mu[n], sd[n] = s.mu, s:div() + 1e-9
end

---------------------------------------------------------------- fill gaps
-- A missing stat is copied from the 7 most similar pool players.
local function fill(r)
  local gaps = {}
  for _, n in ipairs(free) do if not r[n] then gaps[#gaps+1] = n end end
  if #gaps == 0 then return end
  local keep, near = isKeeper(r), {}
  for _, p in ipairs(pool) do
    if p ~= r and isKeeper(p) == keep then
      local d, m = 0, 0
      for _, n in ipairs(free) do
        if r[n] and p[n] then
          d, m = d + ((r[n] - p[n]) / sd[n])^2, m + 1
        end
      end
      near[#near+1] = {d / (m + 1e-9), p}
    end
  end
  table.sort(near, function(a, b) return a[1] < b[1] end)
  for _, n in ipairs(gaps) do
    local s, m = 0, 0
    for _, e in ipairs(near) do
      if e[2][n] then s, m = s + e[2][n], m + 1 end
      if m == 7 then break end
    end
    r[n] = m > 0 and s / m or mu[n]
  end
end

local keeperFlag = {}
for _, set in ipairs{pool, new} do
  for _, r in ipairs(set) do keeperFlag[r] = isKeeper(r) end
end
for _, set in ipairs{pool, new} do
  for _, r in ipairs(set) do fill(r) end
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

local function scores(r, roles)
  local out, best = {}, 0
  for i, role in ipairs(roles) do
    local s, m = 0, 0
    for _, e in ipairs(role) do
      s, m = s + r[e[1]] * e[2], m + e[2]
    end
    out[i] = s / m
    if out[i] > best then best = out[i] end
  end
  return out, best
end

local isGKname = {}
for _, n in ipairs(GK) do isGKname[n] = true end
local keepCols = {"GK Diving","GK Handling","GK Kicking","GK Positioning",
                  "GK Reflexes","Reactions","Composure"}
local outCols = {}
for _, n in ipairs(free) do
  if not isGKname[n] then outCols[#outCols+1] = n end
end

local X, S = {}, {}
for _, set in ipairs{pool, new} do
  for _, r in ipairs(set) do
    local keep = keeperFlag[r]
    local roles, best = scores(r, keep and KEEP or OUT)
    local x = {}
    for _, n in ipairs(keep and keepCols or outCols) do
      x[#x+1] = (r[n] - mu[n]) / sd[n]
    end
    -- keeper stats are spread widely in the pool-wide scaling; rescale
    if keep then
      for i = 1, 5 do x[i] = (r[GK[i]] - 66) / 8 end
    end
    for _, v in ipairs(roles) do x[#x+1] = (v - 62) / 8 end
    X[r], S[r] = x, (best - 65) / 8
  end
end

---------------------------------------------------------------- whom to label
local function dist2(a, b)
  local d = 0
  for i = 1, #a do d = d + (a[i] - b[i])^2 end
  return d
end

local function choose(rows, k)
  local V = {}
  for i, r in ipairs(rows) do
    local v = {}
    for j, x in ipairs(X[r]) do v[j] = x end
    v[#v+1] = 4 * S[r]  -- spread the choices over weak and strong players
    V[i] = v
  end
  local cents, near = {V[ezr.rand(#V)]}, {}
  while #cents < k do  -- k-means++ start
    local total = 0
    for i, v in ipairs(V) do
      local d = dist2(v, cents[#cents])
      if not near[i] or d < near[i] then near[i] = d end
      total = total + near[i]
    end
    local u, pick = ezr.rand() * total, #V
    for i = 1, #V do
      u = u - near[i]
      if u <= 0 then pick = i; break end
    end
    cents[#cents+1] = V[pick]
  end
  for _ = 1, 25 do
    local sums, n = {}, {}
    for _, v in ipairs(V) do
      local at, lo = 1, math.huge
      for c = 1, k do
        local d = dist2(v, cents[c])
        if d < lo then at, lo = c, d end
      end
      if not sums[at] then sums[at], n[at] = {}, 0 end
      n[at] = n[at] + 1
      for j = 1, #v do sums[at][j] = (sums[at][j] or 0) + v[j] end
    end
    for c = 1, k do
      if sums[c] then
        for j = 1, #sums[c] do sums[c][j] = sums[c][j] / n[c] end
        cents[c] = sums[c]
      end
    end
  end
  local used, out = {}, {}
  for c = 1, k do
    local at, lo = nil, math.huge
    for i, v in ipairs(V) do
      local d = dist2(v, cents[c])
      if not used[i] and d < lo then at, lo = i, d end
    end
    used[at] = true
    out[#out+1] = rows[at]
  end
  return out
end

local id, keepers, outfield = {}, {}, {}
for i, r in ipairs(pool) do
  id[r] = i - 1
  local t = keeperFlag[r] and keepers or outfield
  t[#t+1] = r
end

---------------------------------------------------------------- model
local function inverse(A)
  local n, M = #A, {}
  for i = 1, n do
    M[i] = {}
    for j = 1, n do M[i][j] = A[i][j] end
    for j = 1, n do M[i][n+j] = i == j and 1 or 0 end
  end
  for p = 1, n do
    local piv = M[p][p]
    for c = p, 2*n do M[p][c] = M[p][c] / piv end
    for r = 1, n do
      local m = M[r][p]
      if r ~= p and m ~= 0 then
        for c = p, 2*n do M[r][c] = M[r][c] - m * M[p][c] end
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

local function train(rows, y)
  local n, ybar = #rows, 0
  for i = 1, n do ybar = ybar + y[i] / n end
  local best
  for _, lin in ipairs{0.3, 1, 4, 12} do
    for _, rbf in ipairs{0, 3, 10} do
      for _, lam in ipairs{0.3, 1, 2, 4} do
        local function K(a, b)
          local x, z, dot = X[a], X[b], 0
          for j = 1, #x do dot = dot + x[j] * z[j] end
          local v = 100 + 40 * S[a] * S[b] + lin * dot / #x
          if rbf > 0 then
            v = v + rbf * math.exp(-dist2(x, z) / (2 * #x))
          end
          return v
        end
        local A = {}
        for i = 1, n do
          A[i] = {}
          for j = 1, n do
            A[i][j] = K(rows[i], rows[j]) + (i == j and lam or 0)
          end
        end
        local Ai, alpha, err = inverse(A), {}, 0
        for i = 1, n do
          local s = 0
          for j = 1, n do s = s + Ai[i][j] * (y[j] - ybar) end
          alpha[i] = s
          err = err + math.abs(s / Ai[i][i]) / n
        end
        if not best or err < best.err then
          best = {err = err, predict = function(r)
            local s = ybar
            for i = 1, n do s = s + alpha[i] * K(r, rows[i]) end
            return s
          end}
        end
      end
    end
  end
  return best
end

local function learn(group, k)
  local rows, y = choose(group, k), {}
  for i, r in ipairs(rows) do y[i] = oracle.label(id[r])["OVR+"] end
  return train(rows, y)
end

local nk = math.min(KEEPERS, #keepers)
local gkModel  = learn(keepers, nk)
local outModel = learn(outfield, BUDGET - nk)

---------------------------------------------------------------- report
print("Guessing overall rating (OVR) from a player's stats")
print(("Labels bought: %d of %d players."):format(oracle.spent(), #pool))
print(("Typical miss, leave-one-out on bought labels: outfield %.2f, keepers %.2f OVR points.")
      :format(outModel.err, gkModel.err))
print("(Chosen settings were picked using this error, so it is a bit optimistic.)")
print("")
print(" new row  type      guessed OVR")
local guesses = {}
for i, r in ipairs(new) do
  local m = keeperFlag[r] and gkModel or outModel
  local g = math.max(40, math.min(99, m.predict(r)))
  guesses[i] = ("%.1f"):format(g)
  print(("%8d  %-9s %8.1f"):format(
        i - 1, keeperFlag[r] and "keeper" or "outfield", g))
end
print("")
print('{"guesses": [' .. table.concat(guesses, ", ") .. ']}')
