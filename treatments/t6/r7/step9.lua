-- step9.lua: "Spot a player whose stats look like a data entry error"
-- A player's stats move together, so predict each stat from his other stats
-- (ridge fits on the 1000 known players). A value far from its prediction,
-- compared with the usual miss for that stat, looks like a typing mistake.
local ezr    = require"ezr"
local oracle = require"oracle"

-- 1. reuse step2's table and solver: run it quietly and note its locals.
--    No ratings are needed here, so dummy goals stand in and nothing is bought.
local s, say, buy = {}, print, oracle.model
oracle.model = function() return {0, 0} end
print = function()
  local i = 1
  while true do
    local k, v = debug.getlocal(2, i)
    if not k then break end
    s[k], i = v, i + 1 end end
require"step2"
print, oracle.model = say, buy

local tbl, at, solve = s.tbl, s.at, s.solve
local suspects = ezr.Tbl(ezr.csv("../../../data/suspect_reports.csv"))

-- a keeper repeats his GK stats in the summary columns; allow for a typo or two
local function keeper(row)
  local n = 0
  for a, b in pairs{PAC="GK Diving", SHO="GK Handling", PAS="GK Kicking",
                    DRI="GK Reflexes", PHY="GK Positioning"} do
    if row[at[a]] == row[at[b]] then n = n + 1 end end
  return n >= 3 end

-- 2. for one group of players, fit every stat against all the others
local function fit(gk, cols)
  local rows = {}
  for _, r in ipairs(tbl.rows) do
    if keeper(r) == gk then ezr.push(rows, r) end end
  local mu, sd = {}, {}
  for j, c in ipairs(cols) do
    local num = ezr.adds(ezr.map(rows, c.at))
    mu[j], sd[j] = num.mu, num:div() + 1e-32 end
  local function z(r)
    local out = {}
    for j, c in ipairs(cols) do
      local v = r[c.at]
      out[j] = type(v) == "number" and (v - mu[j]) / sd[j] or 0 end
    return out end
  local Z = ezr.map(rows, z)
  local G = {}
  for j = 1, #cols do
    G[j] = {}
    for k = 1, #cols do
      G[j][k] = ezr.sum(Z, function(x) return x[j] * x[k] end) end end
  local models = {}
  for t = 1, #cols do
    local others, A, b = {}, {}, {}
    for j = 1, #cols do
      if j ~= t then ezr.push(others, j) end end
    for i, j in ipairs(others) do
      A[i], b[i] = {}, G[j][t]
      for m, k in ipairs(others) do A[i][m] = G[j][k] + (i == m and 1 or 0) end end
    local beta = solve(A, b)
    local function predict(x)
      local out = 0
      for i, j in ipairs(others) do out = out + beta[i] * x[j] end
      return out end
    local miss = math.sqrt(ezr.sum(Z, function(x)
                   return (x[t] - predict(x))^2 end) / #Z)
    -- never treat a miss of about one point as surprising
    models[t] = {predict = predict, miss = math.max(miss, 1 / sd[t])} end

  -- a row's oddness is its single most surprising stat
  return function(r)
    local x, worst, name, value, expect = z(r), 0, "-", "-", 0
    for t, c in ipairs(cols) do
      local v = r[c.at]
      if v ~= "?" then
        local guess = models[t].predict(x)
        local odd = type(v) ~= "number" and 1000 or
                    math.abs(x[t] - guess) / models[t].miss
        if odd > worst then
          worst, name, value, expect = odd, c.name, v, mu[t] + sd[t] * guess end end end
    return {odd = worst, name = name, value = value, expect = expect} end end

local score = {[true] = fit(true, tbl.cols.x), [false] = fit(false, s.outCols)}
local function check(r) return score[keeper(r)](r) end

-- 3. the bar: only 1 in 100 of the known players looks odder than this
local known = ezr.sorted(ezr.map(tbl.rows, function(r) return check(r).odd end))
local bar = known[math.floor(0.99 * #known)]

local found = {}
for n, row in ipairs(suspects.rows) do
  local c = check(row)
  c.row = n - 1
  if c.odd > bar then ezr.push(found, c) end end
found = ezr.keysort(found, function(c) return -c.odd end)

-- 4. report
print(("Checked %d new reports. Labels bought: %d."):format(#suspects.rows, oracle.spent()))
print(("%d look odder than 99%% of known players; showing up to 10.\n"):format(#found))
print(" row  stat                  entered  expected  oddness")
local json = {}
for _, c in ipairs(ezr.slice(found, 1, 10)) do
  ezr.push(json, c.row)
  print(("%4d  %-20s  %7s  %8.1f  %7.1f"):format(
        c.row, c.name, tostring(c.value), c.expect, c.odd)) end
print(("\nOddness is the miss in typical misses (the bar is %.1f)."):format(bar))
print("These are leads to double-check against the source, not proven errors.")

print('{"suspects": [' .. table.concat(json, ", ") .. ']}')
