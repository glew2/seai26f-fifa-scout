-- step10.lua: "Does our scouting method beat just picking players at random?"
--   "Our method" is the step 1 search for unusually good AND young players.
--   1. label 20 random players: this is what random picking gives
--   2. let the method choose 30 more, each chosen BEFORE its goals are seen
--   3. compare the two groups, and test whether the gap could be luck
--   4. compare the final 10 picks with the best 10 of 50 random picks
--      (simulated from the random sample, so no extra labels are needed)
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local BUDGET, WARM, BATCH, LAMBDA, NOVELTY = 50, 20, 5, 3, 0.08
local TRIALS = 5000

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))
local N, P = #tbl.rows, #tbl.cols.x

local X = {}
for r = 1, N do
  X[r] = {}
  for j, c in ipairs(tbl.cols.x) do
    local v, sd = tbl.rows[r][c.at], c:div()
    X[r][j] = (v == "?" or sd == 0) and 0 or (v - c.mu) / sd end end

local labelled, order = {}, {}
local function buy(r)
  if labelled[r] or #order >= BUDGET then return end
  local got = oracle.label(r - 1) -- oracle counts data rows from 0
  labelled[r] = {ovr = got["OVR+"], age = got["Age-"]}
  order[#order+1] = r end

-- 1. random players
local all = {}
for r = 1, N do all[r] = r end
local mixed = ezr.shuffle(all)
for k = 1, WARM do buy(mixed[k]) end

local OVR, AGE = ezr.Num("OVR+"), ezr.Num("Age-")
for _, r in ipairs(order) do
  OVR:add(labelled[r].ovr); AGE:add(labelled[r].age) end

-- distance to heaven (best rating, youngest); 0 is best
local function d2h(ovr, age)
  local a, b = 1 - OVR:norm(ovr), AGE:norm(age)
  return math.sqrt((a*a + b*b) / 2) end

local function score(r) return d2h(labelled[r].ovr, labelled[r].age) end

local function solve(A, b)
  local n = #b
  for i = 1, n do
    local best = i
    for k = i+1, n do
      if math.abs(A[k][i]) > math.abs(A[best][i]) then best = k end end
    A[i], A[best], b[i], b[best] = A[best], A[i], b[best], b[i]
    for k = i+1, n do
      local f = A[k][i] / A[i][i]
      for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
      b[k] = b[k] - f * b[i] end end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i+1, n do s = s - A[i][j] * w[j] end
    w[i] = s / A[i][i] end
  return w end

local function ridge(key)
  local mean, xbar = 0, {}
  for _, r in ipairs(order) do mean = mean + labelled[r][key] / #order end
  for j = 1, P do
    xbar[j] = 0
    for _, r in ipairs(order) do xbar[j] = xbar[j] + X[r][j] / #order end end
  local A, b = {}, {}
  for i = 1, P do
    A[i], b[i] = {}, 0
    for j = 1, P do A[i][j] = (i == j) and LAMBDA or 0 end end
  for _, r in ipairs(order) do
    local y = labelled[r][key] - mean
    for i = 1, P do
      local xi = X[r][i] - xbar[i]
      b[i] = b[i] + xi * y
      for j = 1, P do A[i][j] = A[i][j] + xi * (X[r][j] - xbar[j]) end end end
  local w = solve(A, b)
  return function(r)
    local s = mean
    for j = 1, P do s = s + w[j] * (X[r][j] - xbar[j]) end
    return s end end

local function novelty(r)
  local lo = math.huge
  for _, s in ipairs(order) do
    lo = math.min(lo, tbl:distx(tbl.rows[r], tbl.rows[s])) end
  return lo end

-- 2. model-guided search (same as step 1)
while #order < BUDGET do
  local fo, fa = ridge("ovr"), ridge("age")
  local pool, guess = {}, {}
  for r = 1, N do
    if not labelled[r] then
      pool[#pool+1] = r
      guess[r] = d2h(fo(r), fa(r)) - NOVELTY * novelty(r) end end
  pool = ezr.keysort(pool, function(r) return guess[r] end)
  for k = 1, math.min(BATCH, #pool) do buy(pool[k]) end end

-- 3. method's choices versus random choices
local function mean(list, lo, hi)
  local s = 0
  for k = lo or 1, hi or #list do s = s + list[k] end
  return s / ((hi or #list) - (lo or 1) + 1) end

local random, guided = {}, {}
for k, r in ipairs(order) do
  table.insert(k <= WARM and random or guided, score(r)) end
table.sort(random); table.sort(guided)

local gap = mean(random) - mean(guided) -- positive: method is better

local pooled = {}
for _, v in ipairs(random) do pooled[#pooled+1] = v end
for _, v in ipairs(guided) do pooled[#pooled+1] = v end
local extreme = 0
for _ = 1, TRIALS do
  local mix = ezr.shuffle(pooled)
  if mean(mix, #guided + 1, #mix) - mean(mix, 1, #guided) >= gap then
    extreme = extreme + 1 end end
local p = (extreme + 1) / (TRIALS + 1)

-- 4. final 10 picks versus best 10 of 50 random players
local ranked = ezr.keysort(order, score)
local picks, top = {}, {}
for k = 1, 10 do
  picks[k] = ranked[k] - 1
  top[k] = score(ranked[k]) end
local ours = mean(top)

local sims, asGood = {}, 0
for t = 1, TRIALS do
  local draw = {}
  for k = 1, BUDGET do draw[k] = random[ezr.rand(#random)] end
  table.sort(draw)
  sims[t] = mean(draw, 1, 10)
  if sims[t] <= ours then asGood = asGood + 1 end end
table.sort(sims)
local typical = sims[math.floor(TRIALS / 2)]
local share = asGood / TRIALS

local yes = gap > 0 and p < 0.05 and not ezr.same(guided, random)
            and ours < typical

local function group(name, from, to, rows)
  local o, a, d = ezr.Num(), ezr.Num(), ezr.Num()
  for k = from, to do
    local r = rows[k]
    o:add(labelled[r].ovr); a:add(labelled[r].age); d:add(score(r)) end
  print(("%-28s %7d  %6.1f  %5.1f  %9.3f"):format(name, d.n, o.mu, a.mu, d.mu)) end

print(("Players: %d. Labels bought: %d of %d."):format(N, oracle.spent(), BUDGET))
print("\nd2h = distance from the ideal of top rating and youngest (0 is best).")
print("\ngroup                        players  rating    age  average d2h")
group("picked at random", 1, WARM, order)
group("chosen by our method", WARM + 1, #order, order)
group("our final 10 picks", 1, 10, ranked)

print(("\nChoice for choice: the method is better by %.3f in d2h."):format(gap))
print(("Chance of a gap that large by luck alone: %.4f"):format(p))
print(("Effect size (Cliff's delta, 0 to 1): %.2f"):format(
  ezr.cliffs(guided, random)))
print(("\nBest 10 of 50: ours average %.3f; random picking typically %.3f (estimated)."):format(
  ours, typical))
print(("Simulated random searches doing as well as ours: %.1f%%"):format(100 * share))

print("\n row  age  rating    d2h  found by")
local wasRandom = {}
for k = 1, WARM do wasRandom[order[k]] = true end
for k = 1, 10 do
  local r = ranked[k]
  print(("%4d  %3d  %6d  %.3f  %s"):format(r - 1, labelled[r].age,
    labelled[r].ovr, score(r), wasRandom[r] and "random draw" or "method")) end

if yes then
  print("\nAnswer: YES. The method's choices are clearly better than random ones.")
else
  print("\nAnswer: NO. These labels do not show that the method reliably beats random.")
end
print("Limits: this is one run with one random seed and only 20 random players.")
print("The best-10-of-50 figure for random picking is simulated by reusing those")
print("20, so it is approximate. The method also learns from the random players.")

print(('{"verdict": "%s", "picks": [%s]}'):format(
  yes and "yes" or "no", table.concat(picks, ", ")))
