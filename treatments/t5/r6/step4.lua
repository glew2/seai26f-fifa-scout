-- step4.lua: "As reports come in one at a time, is this player worth a closer look?"
-- "Worth a closer look" means unusually promising: high OVR and low age.
-- 1. Buy 50 labels from scout1000.csv: 36 typical players (k-means), then 14
--    of the most promising ones, to sharpen the estimates at the top end.
-- 2. Kernel ridge regression guesses OVR and age from the free columns.
-- 3. Each new report is read, scored and decided at once. It is flagged if it
--    ranks in the best 10% of the pool plus all reports seen so far.
local ezr    = require"ezr"
local oracle = require"oracle"

local POOL   = "../../../data/scout1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local TYPICAL, BUDGET, BATCH, SHARE = 36, 50, 7, 0.10
ezr.srand(ezr.the.seed)

---------------------------------------------------------------- data
local function record(names, cells)
  local r = {}
  for j, name in ipairs(names) do
    if type(cells[j]) == "number" then r[name] = cells[j] end
  end
  return r
end

local src = ezr.csv(POOL)
local names, pool = src(), {}
for cells in src do pool[#pool+1] = record(names, cells) end

local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local isGKname = {}
for _, n in ipairs(GK) do isGKname[n] = true end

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

local keeperFlag = {}
for _, r in ipairs(pool) do keeperFlag[r] = isKeeper(r) end

-- A missing stat is copied from the 7 most similar pool players.
local function fill(r)
  local gaps = {}
  for _, n in ipairs(free) do if not r[n] then gaps[#gaps+1] = n end end
  if #gaps == 0 then return end
  local near = {}
  for _, p in ipairs(pool) do
    if p ~= r and keeperFlag[p] == keeperFlag[r] then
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
  local found = {}
  for _, n in ipairs(gaps) do
    local s, m = 0, 0
    for _, e in ipairs(near) do
      if e[2][n] then s, m = s + e[2][n], m + 1 end
      if m == 7 then break end
    end
    found[n] = m > 0 and s / m or mu[n]
  end
  for n, v in pairs(found) do r[n] = v end
end

for _, r in ipairs(pool) do fill(r) end

---------------------------------------------------------------- features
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
      s, m = s + (r[e[1]] or 60) * e[2], m + e[2]
    end
    best = math.max(best, s / m)
  end
  return best
end

local X, S = {}, {}
local function describe(r)
  local keep = keeperFlag[r]
  local best = bestScore(r, keep and KEEP or OUT)
  local x = {}
  for _, n in ipairs(free) do
    if not isGKname[n] then x[#x+1] = (r[n] - mu[n]) / sd[n] end
  end
  for _, n in ipairs(GK) do
    x[#x+1] = keep and ((r[n] or 66) - 66) / 8 or 0
  end
  x[#x+1] = keep and 3 or 0
  -- experience shows as reactions and composure above playing skill
  x[#x+1] = ((r["Reactions"] or best) - best) / 4
  x[#x+1] = ((r["Composure"] or best) - best) / 4
  X[r], S[r] = x, (best - 65) / 8
end
for _, r in ipairs(pool) do describe(r) end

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
    v[#v+1] = 4 * S[r]
    V[i] = v
  end
  local cents, near = {V[ezr.rand(#V)]}, {}
  while #cents < k do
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
  for _ = 1, 20 do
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

local function parts(a, b)
  local x, z, dot, d = X[a], X[b], 0, 0
  for j = 1, #x do
    dot = dot + x[j] * z[j]
    d = d + (x[j] - z[j])^2
  end
  return dot / #x, math.exp(-d / (2 * #x)), S[a] * S[b]
end

-- Settings are chosen by leave-one-out error on the bought labels.
local function train(rows, y, skillWeights)
  local n, ybar = #rows, 0
  for i = 1, n do ybar = ybar + y[i] / n end
  local P = {}
  for i = 1, n do
    P[i] = {}
    for j = 1, n do P[i][j] = {parts(rows[i], rows[j])} end
  end
  local best
  for _, sw in ipairs(skillWeights) do
    for _, lin in ipairs{1, 4, 12} do
      for _, rbf in ipairs{0, 3, 10} do
        for _, lam in ipairs{0.5, 1, 2, 4, 8} do
          local A = {}
          for i = 1, n do
            A[i] = {}
            for j = 1, n do
              local p = P[i][j]
              A[i][j] = 100 + sw * p[3] + lin * p[1] + rbf * p[2]
                        + (i == j and lam or 0)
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
              for i = 1, n do
                local dot, near, skill = parts(r, rows[i])
                s = s + alpha[i] * (100 + sw * skill + lin * dot + rbf * near)
              end
              return s
            end}
          end
        end
      end
    end
  end
  return best
end

---------------------------------------------------------------- buy labels
local id = {}
for i, r in ipairs(pool) do id[r] = i - 1 end

local bought, rows, ovrs, ages = {}, {}, {}, {}
local ovrNorm, ageNorm = ezr.Num("OVR+"), ezr.Num("Age-")
local function buy(r)
  local got = oracle.label(id[r])
  bought[r] = true
  rows[#rows+1] = r
  ovrs[#ovrs+1] = got["OVR+"]
  ages[#ages+1] = got["Age-"]
end

for _, r in ipairs(choose(pool, TYPICAL)) do buy(r) end
-- scales come from the typical players only (the later ones lean strong)
for i = 1, #rows do ovrNorm:add(ovrs[i]); ageNorm:add(ages[i]) end

local function fit()
  return train(rows, ovrs, {10, 40}), train(rows, ages, {0, 10})
end

local function clamp(v, lo, hi) return math.max(lo, math.min(hi, v)) end

local function judge(r, ovrModel, ageModel)
  local ovr = clamp(ovrModel.predict(r), 40, 99)
  local age = clamp(ageModel.predict(r), 16, 45)
  local d = math.sqrt(((1 - ovrNorm:norm(ovr))^2 + ageNorm:norm(age)^2) / 2)
  return d, ovr, age
end

while #rows < BUDGET do
  local ovrModel, ageModel = fit()
  local cand = {}
  for _, r in ipairs(pool) do
    if not bought[r] then
      cand[#cand+1] = {(judge(r, ovrModel, ageModel)), id[r], r}
    end
  end
  table.sort(cand, function(a, b)
    if a[1] == b[1] then return a[2] < b[2] end
    return a[1] < b[1]
  end)
  for j = 1, math.min(BATCH, BUDGET - #rows, #cand) do buy(cand[j][3]) end
end

local ovrModel, ageModel = fit()

local seen = {}
for i, r in ipairs(pool) do seen[i] = (judge(r, ovrModel, ageModel)) end

---------------------------------------------------------------- the stream
print("Which new scouting reports are worth a closer look? (high OVR, young)")
print(("Labels bought: %d of %d pool players."):format(oracle.spent(), #pool))
print(("Typical miss, leave-one-out: %.1f OVR points, %.1f years of age (a bit optimistic).")
      :format(ovrModel.err, ageModel.err))
print(("Rule: flag a report ranking in the best %d%% of everyone seen so far.")
      :format(SHARE * 100))
print("")
print(" row  type      est.OVR  est.age  score(0=best)  decision")

local flagged, row = {}, 0
local stream = ezr.csv(STREAM)
local header = stream()
for cells in stream do
  local r = record(header, cells)
  keeperFlag[r] = isKeeper(r)
  fill(r)
  describe(r)
  local d, ovr, age = judge(r, ovrModel, ageModel)
  local better = 0
  for _, other in ipairs(seen) do
    if other < d then better = better + 1 end
  end
  seen[#seen+1] = d
  local look = better < SHARE * #seen
  if look then flagged[#flagged+1] = row end
  print(("%4d  %-8s %8.1f %8.1f %14.3f  %s"):format(
        row, keeperFlag[r] and "keeper" or "outfield", ovr, age, d,
        look and "LOOK CLOSER" or "pass"))
  io.stdout:flush()
  row = row + 1
end

print("")
print(("Flagged %d of %d reports."):format(#flagged, row))
print("These rest on estimated OVR and age; the new players' true values are unknown.")
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
