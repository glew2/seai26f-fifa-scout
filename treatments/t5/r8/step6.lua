-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
--   "Future star" = like steps 1 and 4: unusually good AND young.
--   1. buy 40 labels: 25 random players, then 15 promising ones
--   2. guess OVR+ and Age- for everyone else with small ridge models
--   3. search for the best rule of at most 3 hand-checkable conditions
--   4. test the rule on up to 10 players it picks that were not used to build it
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local RANDOM, GUIDED, TEST = 25, 15, 10
local BATCH, LAMBDA, STARS, BEAM, BETA = 5, 10, 0.10, 40, 0.7

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))
local N, P = #tbl.rows, #tbl.cols.x

-- standardized free columns, for the ridge models
local X = {}
for r = 1, N do
  X[r] = {}
  for j, c in ipairs(tbl.cols.x) do
    local v, sd = tbl.rows[r][c.at], c:div()
    X[r][j] = (type(v) ~= "number" or sd == 0) and 0 or (v - c.mu) / sd end end

local labelled, order = {}, {}
local function buy(r)
  local got = oracle.label(r - 1) -- oracle counts data rows from 0
  labelled[r] = {ovr = got["OVR+"], age = got["Age-"]}
  order[#order+1] = r end

local all = {}
for r = 1, N do all[r] = r end
local mixed = ezr.shuffle(all)
for k = 1, RANDOM do buy(mixed[k]) end

-- "usual" comes from the random sample only
local OVR, AGE = ezr.Num("OVR+"), ezr.Num("Age-")
for _, r in ipairs(order) do
  OVR:add(labelled[r].ovr); AGE:add(labelled[r].age) end

-- distance to heaven (best rating, youngest); 0 is best
local function d2h(ovr, age)
  local a, b = 1 - OVR:norm(ovr), AGE:norm(age)
  return math.sqrt((a*a + b*b) / 2) end

local function solve(A, b)
  local n = #b
  for i = 1, n do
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

-- estimated distance to heaven for every player (verified where bought)
local function estimate()
  local fo, fa = ridge("ovr"), ridge("age")
  local d = {}
  for r = 1, N do
    local g = labelled[r]
    d[r] = g and d2h(g.ovr, g.age) or d2h(fo(r), fa(r)) end
  return d end

-- 1. guided buying
while #order < RANDOM + GUIDED do
  local d, pool = estimate(), {}
  for r = 1, N do
    if not labelled[r] then pool[#pool+1] = r end end
  pool = ezr.keysort(pool, function(r) return d[r] end)
  for k = 1, BATCH do buy(pool[k]) end end

-- 2. who counts as a star?
local d = estimate()
local ranked = ezr.keysort(all, function(r) return d[r] end)
local NSTAR = math.floor(STARS * N)
local cutoff = d[ranked[NSTAR]]
local star = {}
for k = 1, NSTAR do star[ranked[k]] = true end

-- 3. candidate conditions: whole-number thresholds at each decile
local function passes(r, c)
  local v = tbl.rows[r][c.at]
  if type(v) ~= "number" then return false end
  if c.op == ">=" then return v >= c.v end
  return v <= c.v end

local conds = {}
for _, col in ipairs(tbl.cols.x) do
  local values = {}
  for r = 1, N do
    local v = tbl.rows[r][col.at]
    if type(v) == "number" then values[#values+1] = v end end
  table.sort(values)
  local done = {}
  for q = 1, 19 do
    local v = values[math.max(1, math.floor(q * #values / 20))]
    v = v and math.floor(v + 0.5)
    if v and not done[v] then
      done[v] = true
      for _, op in ipairs{">=", "<="} do
        local c = {name = col.name, at = col.at, op = op, v = v, ok = {}}
        for r = 1, N do c.ok[r] = passes(r, c) end
        conds[#conds+1] = c end end end end

-- F-score of a set of players against the stars
local function score(hits, size)
  if size < 0.03 * N then return 0 end
  local b2 = BETA * BETA
  return (1 + b2) * hits / (b2 * NSTAR + size) end

-- beam search, up to 3 conditions; a longer rule must earn its place
local beam = {{conds = {}, rows = all, score = 0}}
local best = nil
for depth = 1, 3 do
  local found, seen = {}, {}
  for _, rule in ipairs(beam) do
    for ci, c in ipairs(conds) do
      local clash = false
      for _, old in ipairs(rule.conds) do
        if old.at == c.at and old.op == c.op then clash = true end end
      if not clash then
        local hits, size, ok = 0, 0, c.ok
        for _, r in ipairs(rule.rows) do
          if ok[r] then
            size = size + 1
            if star[r] then hits = hits + 1 end end end
        local s = score(hits, size)
        if s > 0 and size < #rule.rows then
          found[#found+1] = {parent = rule, c = c, score = s} end end end end
  found = ezr.keysort(found, function(f) return -f.score end)
  beam = {}
  for _, f in ipairs(found) do
    local list = {}
    for _, c in ipairs(f.parent.conds) do list[#list+1] = c end
    list[#list+1] = f.c
    local names = {}
    for _, c in ipairs(list) do names[#names+1] = c.name .. c.op .. c.v end
    table.sort(names)
    local key = table.concat(names, "&")
    if not seen[key] then
      seen[key] = true
      local rows = {}
      for _, r in ipairs(f.parent.rows) do
        if f.c.ok[r] then rows[#rows+1] = r end end
      beam[#beam+1] = {conds = list, rows = rows, score = f.score} end
    if #beam >= BEAM then break end end
  if beam[1] and (not best or beam[1].score > best.score + 0.01) then
    best = beam[1] end
  if #beam == 0 then break end end

-- 4. fresh check on players the rule picks but that did not shape it
local fresh = {}
for _, r in ipairs(best.rows) do
  if not labelled[r] then fresh[#fresh+1] = r end end
fresh = ezr.some(fresh, TEST)
local tOvr, tAge, tStar = ezr.Num(), ezr.Num(), 0
for _, r in ipairs(fresh) do
  local got = oracle.label(r - 1)
  local ovr, age = got["OVR+"], got["Age-"]
  tOvr:add(ovr); tAge:add(age)
  if d2h(ovr, age) <= cutoff then tStar = tStar + 1 end end

local usualStars = 0
for k = 1, RANDOM do
  if d[order[k]] <= cutoff then usualStars = usualStars + 1 end end

print(("Players: %d. Labels bought: %d of 50."):format(N, oracle.spent()))
print("\nRule of thumb: look closer at a player when ALL of these hold:")
for k, c in ipairs(best.conds) do
  print(("  %d. %s %s %d"):format(k, c.name, c.op, c.v)) end
print(("\nThe rule picks %d of %d players (%.0f%%)."):format(
  #best.rows, N, 100 * #best.rows / N))
if tOvr.n > 0 then
  print(("\nFresh check on %d picked players (not used to build the rule):"):format(tOvr.n))
  print(("  picked by rule : average rating %.1f, age %.1f; stars %d of %d"):format(
    tOvr.mu, tAge.mu, tStar, tOvr.n))
  print(("  random players : average rating %.1f, age %.1f; stars %d of %d"):format(
    OVR.mu, AGE.mu, usualStars, RANDOM)) end
print("\n\"Star\" here means a mix of high rating and youth in roughly the best 10%.")
print("Stars among unchecked players were estimated, and the fresh check is small,")
print("so treat the rule as a first filter, not a verdict.")

local parts = {}
for _, c in ipairs(best.conds) do
  parts[#parts+1] = ('["%s", "%s", %d]'):format(c.name, c.op, c.v) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
