-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A "future star" here means young AND already rated highly for his age group:
-- one of the best 10% when high OVR and low age are weighed equally.
-- 1. Buy 40 labels: 28 spread over weak to strong players, then 12 of the
--    most promising ones.
-- 2. Ridge regression estimates OVR and age for everyone else.
-- 3. Search for the rule (at most 3 conditions) that best picks out the stars.
-- 4. Spend the last 10 labels on random players who match the rule, as a
--    check on players that played no part in building it.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local SPREAD, LEARN, BUDGET, BATCH = 28, 40, 50, 4
local SHARE, LAMBDA, BEAM, MINROWS, BETA2 = 0.10, 8, 60, 25, 0.25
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

local skip = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
              ["Weak foot"]=true, ["Skill moves"]=true}
for _, n in ipairs(GK) do skip[n] = true end

-- rough ability: best 12 skills (outfield) or mean goalkeeping (keepers)
local function ability(r)
  local t = {}
  if isKeeper(r) then
    for _, n in ipairs(GK) do if r[n] then t[#t+1] = r[n] end end
  else
    for _, n in ipairs(free) do
      if not skip[n] and r[n] then t[#t+1] = r[n] end
    end
  end
  table.sort(t, function(a, b) return a > b end)
  local s, m = 0, math.min(12, #t)
  for i = 1, m do s = s + t[i] end
  return m > 0 and s / m or 60
end

---------------------------------------------------------------- features
local stat = {}
for _, n in ipairs(free) do
  local s = ezr.Num(n)
  for _, r in ipairs(players) do if r[n] then s:add(r[n]) end end
  stat[n] = s
end

local able, X = {}, {}
for _, r in ipairs(players) do
  able[r] = ability(r)
  local x = {}
  for _, n in ipairs(free) do
    x[#x+1] = r[n] and (r[n] - stat[n].mu) / (stat[n]:div() + 1e-9) or 0
  end
  x[#x+1] = (able[r] - 65) / 4
  x[#x+1] = ((r["Reactions"] or able[r]) - able[r]) / 4
  x[#x+1] = ((r["Composure"] or able[r]) - able[r]) / 4
  x[#x+1] = isKeeper(r) and 3 or 0
  X[r] = x
end

---------------------------------------------------------------- model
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

local got, bought = {}, {}
local function buy(r)
  got[r] = oracle.label(r.id)
  bought[#bought+1] = r
end

local function ridge(goal)
  local n, d = #bought, #X[bought[1]]
  local ybar, xbar = 0, {}
  for k = 1, d do xbar[k] = 0 end
  for _, r in ipairs(bought) do
    ybar = ybar + got[r][goal] / n
    for k = 1, d do xbar[k] = xbar[k] + X[r][k] / n end
  end
  local A, b = {}, {}
  for i = 1, d do
    A[i], b[i] = {}, 0
    for j = 1, d do A[i][j] = i == j and LAMBDA or 0 end
  end
  for _, r in ipairs(bought) do
    local z = {}
    for k = 1, d do z[k] = X[r][k] - xbar[k] end
    for i = 1, d do
      b[i] = b[i] + z[i] * (got[r][goal] - ybar)
      for j = 1, d do A[i][j] = A[i][j] + z[i] * z[j] end
    end
  end
  local w = solve(A, b)
  return function(r)
    local s = ybar
    for k = 1, d do s = s + w[k] * (X[r][k] - xbar[k]) end
    return s
  end
end

---------------------------------------------------------------- buy labels
local ordered = ezr.keysort(players, function(r) return able[r] end)
for i = 1, SPREAD do
  local lo = math.floor((i - 1) * #ordered / SPREAD) + 1
  local hi = math.floor(i * #ordered / SPREAD)
  buy(ordered[ezr.rand(lo, hi)])
end

-- scales come from the spread-out sample only
local ovrNum, ageNum = ezr.Num("OVR+"), ezr.Num("Age-")
for _, r in ipairs(bought) do
  ovrNum:add(got[r]["OVR+"]); ageNum:add(got[r]["Age-"])
end

local function distance(ovr, age)
  return math.sqrt(((1 - ovrNum:norm(ovr))^2 + ageNum:norm(age)^2) / 2)
end

-- true value if bought, otherwise estimated
local function scoreAll()
  local ovr, age = ridge("OVR+"), ridge("Age-")
  local d = {}
  for _, r in ipairs(players) do
    if got[r] then d[r] = distance(got[r]["OVR+"], got[r]["Age-"])
    else d[r] = distance(ovr(r), age(r)) end
  end
  return d
end

while #bought < LEARN do
  local d, pool = scoreAll(), {}
  for _, r in ipairs(players) do
    if not got[r] then pool[#pool+1] = r end
  end
  pool = ezr.keysort(pool, function(r) return d[r] end)
  for j = 1, math.min(BATCH, LEARN - #bought) do buy(pool[j]) end
end

---------------------------------------------------------------- who is a star
local d = scoreAll()
local ranked = ezr.keysort(players, function(r) return d[r] end)
local total = math.floor(SHARE * #players)
local cutoff = d[ranked[total]]
local star = {}
for i, r in ipairs(players) do star[i] = d[r] <= cutoff end

---------------------------------------------------------------- rule search
local conds = {}
for c, n in ipairs(free) do
  local values = {}
  for _, r in ipairs(players) do
    if r[n] then values[#values+1] = r[n] end
  end
  table.sort(values)
  local used = {}
  for q = 2, 18 do
    local v = values[math.max(1, math.floor(q / 20 * #values))]
    if v then
      v = math.floor(v)
      for _, op in ipairs{">=", "<="} do
        if not used[op .. v] then
          used[op .. v] = true
          local pass = {}
          for i, r in ipairs(players) do
            local x = r[n]
            if x then
              if op == ">=" then pass[i] = x >= v else pass[i] = x <= v end
            else
              pass[i] = false
            end
          end
          conds[#conds+1] = {name = n, op = op, v = v, pass = pass,
                             slot = c .. op, at = #conds + 1}
        end
      end
    end
  end
end

local everyone = {}
for i = 1, #players do everyone[i] = i end

local best
local beam = {{list = {}, rows = everyone, slots = {}}}
for depth = 1, 3 do
  local found, seen = {}, {}
  for _, rule in ipairs(beam) do
    for _, c in ipairs(conds) do
      if not rule.slots[c.slot] then
        local n, hits = 0, 0
        for _, i in ipairs(rule.rows) do
          if c.pass[i] then
            n = n + 1
            if star[i] then hits = hits + 1 end
          end
        end
        if n >= MINROWS and n < #rule.rows then
          local ids = {c.at}
          for _, old in ipairs(rule.list) do ids[#ids+1] = old.at end
          table.sort(ids)
          local key = table.concat(ids, ",")
          if not seen[key] then
            seen[key] = true
            found[#found+1] = {score = (1 + BETA2) * hits / (n + BETA2 * total),
                               rule = rule, cond = c, n = n, hits = hits,
                               order = #found}
          end
        end
      end
    end
  end
  table.sort(found, function(a, b)
    if a.score == b.score then return a.order < b.order end
    return a.score > b.score
  end)
  beam = {}
  for j = 1, math.min(BEAM, #found) do
    local f = found[j]
    local list, slots, rows = {}, {[f.cond.slot] = true}, {}
    for k, old in ipairs(f.rule.list) do list[k] = old; slots[old.slot] = true end
    list[#list+1] = f.cond
    for _, i in ipairs(f.rule.rows) do
      if f.cond.pass[i] then rows[#rows+1] = i end
    end
    beam[j] = {list = list, slots = slots, rows = rows,
               score = f.score, n = f.n, hits = f.hits}
  end
  -- a longer rule must be clearly better to be worth remembering
  if beam[1] and (not best or beam[1].score > best.score + 0.01) then
    best = beam[1]
  end
end

---------------------------------------------------------------- fresh check
local fresh = {}
for _, i in ipairs(best.rows) do
  if not got[players[i]] then fresh[#fresh+1] = players[i] end
end
fresh = ezr.some(fresh, BUDGET - #bought)
for _, r in ipairs(fresh) do buy(r) end

local function summary(set)
  local ovr, age, hits = 0, 0, 0
  for _, r in ipairs(set) do
    local o, a = got[r]["OVR+"], got[r]["Age-"]
    ovr, age = ovr + o / #set, age + a / #set
    if distance(o, a) <= cutoff then hits = hits + 1 end
  end
  return ovr, age, hits
end

local base = {}
for i = 1, SPREAD do base[i] = bought[i] end

---------------------------------------------------------------- report
print("A rule of thumb for spotting a future star (young and highly rated)")
print(("Labels bought: %d of %d players."):format(oracle.spent(), #players))
print("")
print("Flag a player when ALL of these hold:")
for k, c in ipairs(best.list) do
  print(("  %d. %s %s %d"):format(k, c.name, c.op, c.v))
end
print("(A report missing one of these stats does not pass.)")
print("")
print(("In the file, %d of %d players pass the rule."):format(best.n, #players))
print(("Estimated stars among them: %d (%.0f%%), against %.0f%% of all players."):format(
      best.hits, 100 * best.hits / best.n, 100 * SHARE))
print(("The rule catches about %.0f%% of the estimated stars."):format(
      100 * best.hits / total))
print("(These figures rest mostly on estimated OVR and age, so they are optimistic.)")
print("")
if #fresh > 0 then
  print("Check on random matching players not used to build the rule:")
  print("   row  OVR  age  star?")
  for _, r in ipairs(fresh) do
    local o, a = got[r]["OVR+"], got[r]["Age-"]
    print(("%6d %4d %4d  %s"):format(
          r.id, o, a, distance(o, a) <= cutoff and "yes" or "no"))
  end
  local ovr, age, hits = summary(fresh)
  local bovr, bage, bhits = summary(base)
  print(("Rule matches: mean OVR %.1f, mean age %.1f, stars %d of %d."):format(
        ovr, age, hits, #fresh))
  print(("Spread-out sample for comparison: mean OVR %.1f, mean age %.1f, stars %d of %d."):format(
        bovr, bage, bhits, #base))
  print("This is a small check, so treat the rate as rough.")
else
  print("No unlabelled matching players were left for a fresh check.")
end
print("")
print("Use the rule to decide whom to watch, not as proof a player will become a star.")

local parts = {}
for k, c in ipairs(best.list) do
  parts[k] = ('["%s", "%s", %d]'):format(c.name, c.op, c.v)
end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
