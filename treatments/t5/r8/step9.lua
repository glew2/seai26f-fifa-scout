-- step9.lua: "Spot a player whose stats look like a data entry error"
--   1. learn from scout1000 how each stat normally follows from the others
--      (keepers and outfield players separately)
--   2. check each new report for impossible values (out of range, missing,
--      fractions where whole numbers belong)
--   3. flag stats that are far from what the player's other stats imply
--   Only free columns are used, so no labels are bought.
local ezr = require"ezr"

local FILE    = "../../../data/scout1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local TOP, MINBAR, FLOOR = 10, 1.3, 2

local function load(file)
  local src = ezr.csv(file)
  local names = src()
  local players = {}
  for row in src do
    local p = {}
    for at, name in ipairs(names) do p[name] = row[at] end
    players[#players+1] = p end
  return players, names end

local train, names = load(FILE)
local test = load(SUSPECT)

local function average(p, list)
  local s, n = 0, 0
  for _, name in ipairs(list) do
    if type(p[name]) == "number" then s, n = s + p[name], n + 1 end end
  return n > 0 and s / n or 0 end

-- uses averages, so one bad entry rarely changes the group
local function isKeeper(p)
  return average(p, {"GK Diving", "GK Handling", "GK Positioning",
                     "GK Reflexes"}) > 40
     and average(p, {"Finishing", "Dribbling", "Standing Tackle",
                     "Short Passing"}) < 40 end

local function limits(name)
  if name == "Weak foot" or name == "Skill moves" then return 1, 5 end
  return 1, 99 end

local function usable(v, name)
  local lo, hi = limits(name)
  return type(v) == "number" and v >= lo and v <= hi end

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

local function quantile(list, q)
  table.sort(list)
  return list[math.max(1, math.ceil(q * #list))] end

-- standardized stats; unusable values count as "average"
local function scaled(m, p)
  local z = {}
  for j, name in ipairs(m.cols) do
    local v = p[name]
    z[j] = (usable(v, name) and m.sd[j] > 0) and (v - m.mu[j]) / m.sd[j] or 0 end
  return z end

local function predict(m, z, t)
  local s, w = 0, m.w[t]
  for k, j in ipairs(m.others[t]) do s = s + w[k] * z[j] end
  return m.mu[t] + m.sd[t] * s end

-- one model per group: each stat predicted from all the others
local function learn(rows, keeper, lambda)
  local m = {cols = {}, mu = {}, sd = {}, whole = {}, w = {}, others = {},
             spread = {}}
  for _, name in ipairs(names) do
    local goal = name:find"[+-]$"
    if not goal and (keeper or not name:find"^GK ") then
      m.cols[#m.cols+1] = name end end
  for j, name in ipairs(m.cols) do
    local num = ezr.Num(name)
    m.whole[j] = true
    for _, p in ipairs(rows) do
      if type(p[name]) == "number" then
        num:add(p[name])
        if p[name] % 1 ~= 0 then m.whole[j] = false end end end
    m.mu[j], m.sd[j] = num.mu, num:div() end
  local Z, G, n = {}, {}, #m.cols
  for i, p in ipairs(rows) do Z[i] = scaled(m, p) end
  for a = 1, n do
    G[a] = {}
    for b = 1, n do
      local s = 0
      for i = 1, #Z do s = s + Z[i][a] * Z[i][b] end
      G[a][b] = s end end
  for t = 1, n do
    local others, A, b = {}, {}, {}
    for j = 1, n do if j ~= t then others[#others+1] = j end end
    for a, j in ipairs(others) do
      A[a], b[a] = {}, G[j][t]
      for c, k in ipairs(others) do
        A[a][c] = G[j][k] + (a == c and lambda or 0) end end
    m.others[t], m.w[t] = others, solve(A, b)
    -- how large a miss is still normal for this stat?
    local miss = {}
    for i, p in ipairs(rows) do
      local v = p[m.cols[t]]
      if type(v) == "number" then
        miss[#miss+1] = math.abs(v - predict(m, Z[i], t)) end end
    local stretch = keeper and 1.3 or 1.05 -- in-sample misses are optimistic
    m.spread[t] = math.max(FLOOR, stretch * (quantile(miss, 0.99) or FLOOR)) end
  return m end

local groups = {[true] = {}, [false] = {}}
for _, p in ipairs(train) do table.insert(groups[isKeeper(p)], p) end
local models = {[false] = learn(groups[false], false, 2)}
models[true] = #groups[true] > 10 and learn(groups[true], true, 8)
               or models[false]

-- score one player; also say which entries look wrong
local function inspect(p)
  local keeper = isKeeper(p)
  local m = models[keeper]
  local z = scaled(m, p)
  local found, hard = {}, 0
  for t, name in ipairs(m.cols) do
    local v, why = p[name], nil
    local lo, hi = limits(name)
    if type(v) ~= "number" then why = "missing or not a number"
    elseif v < lo or v > hi then why = ("outside %d to %d"):format(lo, hi)
    elseif m.whole[t] and v % 1 ~= 0 then why = "should be a whole number" end
    local expect = predict(m, z, t)
    local ratio = usable(v, name) and math.abs(v - expect) / m.spread[t] or 0
    if why then hard = hard + 1 end
    found[#found+1] = {name = name, t = t, value = v, expect = expect,
                       ratio = ratio, why = why} end
  -- outfield keeper columns are filler: only check their range
  if not keeper then
    for _, name in ipairs(names) do
      if name:find"^GK " and not usable(p[name], name) then
        hard = hard + 1
        found[#found+1] = {name = name, value = p[name], ratio = 0,
                           why = "missing or outside 1 to 99"} end end end
  found = ezr.keysort(found, function(f)
    return f.why and -1000 or -f.ratio end)
  local first, second = 0, 0
  for _, f in ipairs(found) do
    if f.ratio > first then first, second = f.ratio, first
    elseif f.ratio > second then second = f.ratio end end
  local score = first + 0.25 * math.max(0, second - 1) + 10 * hard
  return {score = score, found = found, keeper = keeper, m = m, z = z} end

-- which single entry, if corrected, best explains the whole report?
local function culprit(p, r)
  if r.found[1].why then return r.found[1] end
  local m, best, low = r.m, r.found[1], math.huge
  for k = 1, math.min(6, #r.found) do
    local c = r.found[k]
    local z = {}
    for j = 1, #r.z do z[j] = r.z[j] end
    if m.sd[c.t] > 0 then z[c.t] = (c.expect - m.mu[c.t]) / m.sd[c.t] end
    local left = 0
    for t, name in ipairs(m.cols) do
      if t ~= c.t and usable(p[name], name) then
        left = left + ((p[name] - predict(m, z, t)) / m.spread[t])^2 end end
    if left < low then best, low = c, left end end
  return best end

-- the bar for "odd" comes from the scout1000 players
local usual = {}
for i, p in ipairs(train) do usual[i] = inspect(p).score end
local bar = math.max(MINBAR, quantile(usual, 0.99))

local results = {}
for i, p in ipairs(test) do
  local r = inspect(p)
  r.row, r.p = i - 1, p
  results[i] = r end
results = ezr.keysort(results, function(r) return -r.score end)

print(("Reports checked: %d (learned from %d players; labels bought: 0)."):format(
  #test, #train))
print(("A report is suspect if its oddness score is above %.2f."):format(bar))
print("\n row  score  most likely wrong entry")

local suspects = {}
for _, r in ipairs(results) do
  if #suspects < TOP and r.score > bar then
    suspects[#suspects+1] = r.row
    local c = culprit(r.p, r)
    local note = c.why or ("others suggest about %.0f"):format(c.expect)
    print(("%4d %6.2f  %s = %s (%s)"):format(
      r.row, r.score, c.name, tostring(c.value), note)) end end

if #suspects == 0 and results[1] then
  suspects[1] = results[1].row
  print(("No report clearly stands out; the oddest is row %d (score %.2f)."):format(
    results[1].row, results[1].score)) end

print("\nThese are suspicions, not proof: an unusual player can look like a typo.")
print("Small errors that still fit the other stats cannot be detected this way.")
print("Please check the flagged entries against the original reports.")
print('{"suspects": [' .. table.concat(suspects, ", ") .. ']}')
