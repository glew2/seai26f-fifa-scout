-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- 1) Buy 40 labels: typical players of 30 groups, then 10 promising ones.
-- 2) Guess OVR and age for everyone else from the free columns (kernel ridge),
--    and score each player's distance to "high OVR and young".
-- 3) Search for at most 3 hand-checkable conditions that pick out players
--    with the best scores, while still matching a useful number of players.
-- 4) Spend the last 10 labels on random players the rule picks, as a check.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA     = "../../../data/scout1000.csv"
local BUILD    = 40
local DIVERSE  = 30
local CHECK    = 10
local BATCH    = 5
local MINMATCH = 40    -- a rule must match at least this many known players
local SHRINK   = 20    -- distrust rules that match only a few
local BEAM     = 40

ezr.srand(ezr.the.seed)

local src = ezr.csv(DATA)
local names, old = src(), {}
for r in src do
  local p = {id = #old}
  for j, n in ipairs(names) do p[n] = r[j] end
  old[#old + 1] = p
end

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

local function profile(p, weights)
  local s, w = 0, 0
  for _, n in ipairs(xs) do
    local k = weights[n]
    if k then s, w = s + k * val(p, n), w + k end
  end
  return s / w
end

for _, p in ipairs(old) do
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
  local got = oracle.label(p.id)
  p.ovr, p.age = got["OVR+"], got["Age-"]
  seen[p] = true
  lab[#lab + 1] = p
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

-- kernel ridge on what a straight line leaves over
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
    for _, linear in ipairs{0.3, 1, 3} do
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
  return function(p)
    local s = line(p)
    for i = 1, m do
      s = s + best.alpha[i] * kernel(p, lab[i], best.width, best.linear)
    end
    return s
  end
end

-- distance of every player to "high OVR, young" (real labels where bought)
local function model()
  local fo, fa = learn("ovr", true), learn("age", false)
  local no, na = ezr.Num("OVR+"), ezr.Num("Age-")
  local guess = {}
  for i, p in ipairs(old) do
    local o, a = p.ovr, p.age
    if not seen[p] then o, a = fo(p), fa(p) end
    guess[i] = {o, a}
    no:add(o)
    na:add(a)
  end
  local function judge(o, a)
    local u = math.abs(no:norm(o) - no.heaven)
    local v = math.abs(na:norm(a) - na.heaven)
    return math.sqrt((u * u + v * v) / 2)
  end
  local d = {}
  for i = 1, #old do d[i] = judge(guess[i][1], guess[i][2]) end
  return d, judge
end

local typical = medoids(DIVERSE)
for _, p in ipairs(typical) do
  if not seen[p] then buy(p) end
end
for _, p in ipairs(ezr.shuffle(old)) do
  if #lab < DIVERSE and not seen[p] then buy(p) end
end

while #lab < BUILD do
  local d = model()
  local todo = {}
  for i, p in ipairs(old) do
    if not seen[p] then todo[#todo + 1] = i end
  end
  todo = ezr.keysort(todo, function(i) return d[i] end)
  for k = 1, math.min(BATCH, BUILD - #lab) do buy(old[todo[k]]) end
end

local d, judge = model()

-- rule search ------------------------------------------------
local mean = 0
for i = 1, #old do mean = mean + d[i] / #old end

local conds = {}
for _, n in ipairs(xs) do
  if not n:find"^GK" then
    local vs = {}
    for _, p in ipairs(old) do
      if type(p[n]) == "number" then vs[#vs + 1] = p[n] end
    end
    table.sort(vs)
    local used = {}
    for q = 1, 19 do
      local v = vs[math.max(1, math.floor(q * #vs / 20))]
      if v then
        v = math.floor(v + 0.5)
        if not used[v] then
          used[v] = true
          for _, op in ipairs{">=", "<="} do
            local ok = {}
            for i, p in ipairs(old) do
              local x = p[n]
              if type(x) == "number" then
                if op == ">=" then ok[i] = x >= v else ok[i] = x <= v end
              else
                ok[i] = false
              end
            end
            conds[#conds + 1] = {name = n, op = op, v = v, ok = ok}
          end
        end
      end
    end
  end
end

local everyone = {}
for i = 1, #old do everyone[i] = i end

local beam = {{conds = {}, rows = everyone, score = 0, used = {}}}
local winner
for size = 1, 3 do
  local found, dup = {}, {}
  for _, rule in ipairs(beam) do
    for c, cond in ipairs(conds) do
      local key = cond.name .. cond.op
      if not rule.used[key] then
        local n, gain, ok = 0, 0, cond.ok
        for _, i in ipairs(rule.rows) do
          if ok[i] then n, gain = n + 1, gain + mean - d[i] end
        end
        if n >= MINMATCH and n < #rule.rows then
          local ids = {c}
          for _, j in ipairs(rule.conds) do ids[#ids + 1] = j end
          table.sort(ids)
          local sig = table.concat(ids, ",")
          if not dup[sig] then
            dup[sig] = true
            found[#found + 1] = {conds = ids, from = rule, cond = cond,
              score = gain / (n + SHRINK)}
          end
        end
      end
    end
  end
  table.sort(found, function(a, b)
    if a.score ~= b.score then return a.score > b.score end
    return table.concat(a.conds, ",") < table.concat(b.conds, ",")
  end)
  beam = {}
  for k = 1, math.min(BEAM, #found) do
    local f = found[k]
    local rows, used = {}, {}
    for _, i in ipairs(f.from.rows) do
      if f.cond.ok[i] then rows[#rows + 1] = i end
    end
    for key in pairs(f.from.used) do used[key] = true end
    used[f.cond.name .. f.cond.op] = true
    beam[k] = {conds = f.conds, rows = rows, used = used, score = f.score}
  end
  -- a longer rule must earn its extra condition
  if beam[1] and (not winner or beam[1].score > winner.score * 1.03) then
    winner = beam[1]
  end
  if #beam == 0 then break end
end

-- fresh check on players the rule picks but we have not bought
local fresh = {}
for _, i in ipairs(winner.rows) do
  if not seen[old[i]] then fresh[#fresh + 1] = old[i] end
end
local test = ezr.some(fresh, CHECK)
for _, p in ipairs(test) do buy(p) end

local function average(t, key)
  if #t == 0 then return 0 end
  return ezr.sum(t, function(p) return p[key] end) / #t
end

local sorted = {}
for i = 1, #old do sorted[i] = d[i] end
table.sort(sorted)
local bar = sorted[math.floor(#old / 10)]
local hits = 0
for _, p in ipairs(test) do
  if judge(p.ovr, p.age) <= bar then hits = hits + 1 end
end

-- results ----------------------------------------------------
print("A rule of thumb for spotting a future star (good AND young)")
print(("Labels bought: %d of %d players"):format(oracle.spent(), #old))
print("")
print("Look closer when ALL of these are true:")
local json = {}
for k, c in ipairs(winner.conds) do
  local cond = conds[c]
  print(("  %d. %s %s %d"):format(k, cond.name, cond.op, cond.v))
  json[k] = ('["%s", "%s", %d]'):format(cond.name, cond.op, cond.v)
end
print("")
print(("The rule picks %d of %d known players (%.0f%%)."):format(
  #winner.rows, #old, 100 * #winner.rows / #old))
print("")
print(("%-34s %8s %8s"):format("", "mean OVR", "mean age"))
print(("%-34s %8.1f %8.1f"):format(
  ("typical players (%d labels)"):format(DIVERSE),
  average(ezr.slice(lab, 1, DIVERSE), "ovr"),
  average(ezr.slice(lab, 1, DIVERSE), "age")))
if #test > 0 then
  print(("%-34s %8.1f %8.1f"):format(
    ("rule picks, fresh check (%d labels)"):format(#test),
    average(test, "ovr"), average(test, "age")))
  print(("%d of those %d fresh picks reach the estimated best-10%% score.")
    :format(hits, #test))
end
print("")
print("Caution: this is a shortcut, not a verdict. It will miss some stars and")
print("flag some ordinary players. It was built from estimates based on a few")
print("labels, and the fresh check is small. It shows who is good for his age")
print("now, not who is certain to improve. Always confirm age and watch him play.")
print('{"rule": [' .. table.concat(json, ", ") .. ']}')
