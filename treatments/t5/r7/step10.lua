-- step10.lua: "Does our scouting method beat just picking players at random?"
-- 1) Buy 20 players chosen purely at random: this is the random yardstick,
--    and also the first lessons for our guesser.
-- 2) Spend the other 30 labels our way: guess OVR and age from the free
--    columns (kernel ridge), buy the most promising, refit, repeat.
-- 3) Compare the two groups, and compare our 10 picks with what random
--    scouting would give for the same 50 labels (the best 10 of 50 random
--    players are its top fifth, estimated here by the best 4 of 20).
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA    = "../../../data/scout1000.csv"
local BUDGET  = 50
local RANDOM  = 20
local BATCH   = 3
local PICKS   = 10
local TRIALS  = 10000
local WIDTH, LINEAR, LAMBDA = 2, 1, 0.3

ezr.srand(ezr.the.seed)

local src = ezr.csv(DATA)
local names, players = src(), {}
for r in src do
  local p = {id = #players}
  for j, n in ipairs(names) do p[n] = r[j] end
  players[#players + 1] = p
end

-- free columns, standardized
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

local SKIP = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
  ["Weak foot"]=true, ["Skill moves"]=true}

for _, p in ipairs(players) do
  local gk = p["GK Diving"] == p.PAC and p["GK Handling"] == p.SHO
         and p["GK Kicking"] == p.PAS
  local z, strong = {}, {}
  for _, n in ipairs(xs) do
    z[#z + 1] = (n:find"^GK" and not gk) and 0 or std(p, n)
    if not SKIP[n] and (gk == (n:find"^GK" ~= nil)) then
      strong[#strong + 1] = val(p, n)
    end
  end
  -- a player's level: the average of his strongest skills
  table.sort(strong, function(a, b) return a > b end)
  local top, sum = math.min(gk and 4 or 12, #strong), 0
  for i = 1, top do sum = sum + strong[i] end
  z[#z + 1] = gk and 4 or 0
  z[#z + 1] = (sum / math.max(1, top) - 65) / 3
  z[#z + 1] = std(p, "Reactions")
  p.z = z
end
local DIM = #players[1].z

local function kernel(a, b)
  local dot, d2, u, v = 0, 0, a.z, b.z
  for j = 1, DIM do
    local x, y = u[j], v[j]
    dot = dot + x * y
    d2 = d2 + (x - y) * (x - y)
  end
  return math.exp(-d2 / (WIDTH * DIM)) + LINEAR * dot / DIM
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

-- solve A x = b (A symmetric positive definite)
local function solve(A, b)
  local n = #b
  for c = 1, n do
    for r = c + 1, n do
      local f = A[r][c] / A[c][c]
      for j = c, n do A[r][j] = A[r][j] - f * A[c][j] end
      b[r] = b[r] - f * b[c]
    end
  end
  local x = {}
  for r = n, 1, -1 do
    local s = b[r]
    for j = r + 1, n do s = s - A[r][j] * x[j] end
    x[r] = s / A[r][r]
  end
  return x
end

local function learn(key)
  local train, m, my = ezr.slice(lab), #lab, 0
  for _, p in ipairs(train) do my = my + p[key] / m end
  local A, b = {}, {}
  for i = 1, m do
    A[i], b[i] = {}, train[i][key] - my
    for j = 1, m do
      A[i][j] = kernel(train[i], train[j]) + (i == j and LAMBDA or 0)
    end
  end
  local alpha = solve(A, b)
  return function(p)
    local s = my
    for i = 1, m do s = s + alpha[i] * kernel(p, train[i]) end
    return s
  end
end

-- step 1: the random group
local random = ezr.some(players, RANDOM)
for _, p in ipairs(random) do buy(p) end

-- distance to the ideal (high OVR, young); the scale comes from the
-- random group, so it is not tilted by whom our method chose
local no, na = ezr.Num("OVR+"), ezr.Num("Age-")
for _, p in ipairs(random) do
  no:add(p.ovr)
  na:add(p.age)
end
local function d2h(o, a)
  local u = math.abs(no:norm(o) - no.heaven)
  local v = math.abs(na:norm(a) - na.heaven)
  return math.sqrt((u * u + v * v) / 2)
end

-- step 2: our method
local ours = {}
while #lab < BUDGET do
  local fo, fa = learn("ovr"), learn("age")
  local todo, score = {}, {}
  for _, p in ipairs(players) do
    if not seen[p] then
      todo[#todo + 1] = p
      score[p] = d2h(fo(p), fa(p))
    end
  end
  if #todo == 0 then break end
  todo = ezr.keysort(todo, function(p) return score[p] end)
  for k = 1, math.min(BATCH, BUDGET - #lab, #todo) do
    buy(todo[k])
    ours[#ours + 1] = todo[k]
  end
end

-- step 3: compare
for _, p in ipairs(lab) do p.d = d2h(p.ovr, p.age) end

local function mean(t, key)
  return ezr.sum(t, function(p) return p[key] end) / #t
end

local function best(t, k)
  return ezr.slice(ezr.keysort(t, function(p) return p.d end), 1, k)
end

local picks = best(lab, PICKS)
local topFifth = best(random, math.floor(RANDOM / 5))

-- could the gap between the two groups be luck? shuffle who is in which
local gap = mean(random, "d") - mean(ours, "d")
local hits = 0
for _ = 1, TRIALS do
  local mix = ezr.shuffle(lab)
  local a = ezr.slice(mix, 1, #random)
  local b = ezr.slice(mix, #random + 1)
  if mean(a, "d") - mean(b, "d") >= gap then hits = hits + 1 end
end
local luck = (hits + 1) / (TRIALS + 1)

-- how often do 10 random players do as well as our 10 picks?
local asGood, goal = 0, mean(picks, "d")
for _ = 1, TRIALS do
  if mean(ezr.some(random, PICKS), "d") <= goal then asGood = asGood + 1 end
end

local yes = gap > 0 and luck < 0.05 and goal < mean(topFifth, "d")

print("Does our scouting method beat picking players at random?")
print(("Labels bought: %d of %d players (%d at random, %d by our method)")
  :format(oracle.spent(), #players, #random, #ours))
print("d2h = distance to the ideal young star (0 is best)")
print("")
print(("%-38s %8s %8s %7s"):format("group", "mean OVR", "mean age", "d2h"))
local function row(text, t)
  print(("%-38s %8.1f %8.1f %7.3f"):format(
    text, mean(t, "ovr"), mean(t, "age"), mean(t, "d")))
end
row(("players picked at random (%d)"):format(#random), random)
row(("players our method chose to check (%d)"):format(#ours), ours)
row("random scouting, top fifth (estimate)", topFifth)
row(("our final %d picks"):format(#picks), picks)
print("")
print(("Chance our method's group is this much better by luck: %.4f")
  :format(luck))
print(("10 random players matched our 10 picks in %.2f%% of %d tries.")
  :format(100 * asGood / TRIALS, TRIALS))
print("")
print(("%4s %5s %4s %4s %6s  %s"):format(
  "rank", "row", "OVR", "age", "d2h", "found by"))
local wasRandom = {}
for _, p in ipairs(random) do wasRandom[p] = true end
local json = {}
for k, p in ipairs(picks) do
  print(("%4d %5d %4d %4d %6.3f  %s"):format(
    k, p.id, p.ovr, p.age, p.d, wasRandom[p] and "random" or "our method"))
  json[k] = p.id
end
print("")
if yes then
  print("Answer: yes. Our method finds better young players than random picking.")
else
  print("Answer: no. These labels do not clearly show our method beating chance.")
end
print("Caution: this is one run with a small random group, and the top-fifth")
print("figure is a rough estimate from only a few players. Our method also")
print("learned from the random group, which is counted in its 50 labels.")
print(('{"verdict": "%s", "picks": [%s]}'):format(
  yes and "yes" or "no", table.concat(json, ", ")))
