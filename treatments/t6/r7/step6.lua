-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- Star = high OVR+ and young (step1's d2h). The rule is the path to the best
-- leaf of a small ezr tree, grown on the 50 players that step4 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

-- 1. reuse step4's scouting (25 active + 25 random labels): run it quietly,
--    and remember every label it buys
local bought, buy, say = {}, oracle.model, print
oracle.model = function(x, n)
  local y = buy(x, n)
  bought[table.concat(x, ",")] = y
  return y end
print = function() end
require"step4"
print, oracle.model = say, buy

-- 2. put those labels back on their rows
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local lab = {}
for _, row in ipairs(tbl.rows) do
  local y = bought[table.concat(ezr.map(tbl.cols.x,
              function(c) return row[c.at] end), ",")]
  if y then
    for j, c in ipairs(tbl.cols.y) do row[c.at] = c:add(y[j]) end
    ezr.push(lab, row) end end

-- 3. grow a tree at most 3 deep, then find its best leaf
ezr.the.maxd, ezr.the.leaf = 3, 5
local function best(t, path)
  if not t.at then return t.mu, path end
  local function go(kid, op)
    local p = ezr.copy(path)
    ezr.push(p, {at = t.at, op = op, v = t.v})
    return best(kid, p) end
  local a, pa = go(t.yes, "<=")
  local b, pb = go(t.no, ">")
  if a <= b then return a, pa end
  return b, pb end

local _, path = best(ezr.Tree(tbl, lab), {})

-- 4. rewrite "> v" as ">= next value seen", and keep only the tightest
--    of any repeated condition
local rule, seen = {}, {}
for _, s in ipairs(path) do
  local v = s.v
  if s.op == ">" then
    s.op, v = ">=", math.huge
    for _, row in ipairs(tbl.rows) do
      local x = row[s.at]
      if x ~= "?" and x > s.v and x < v then v = x end end end
  local key = s.at .. s.op
  if not seen[key] then
    seen[key] = ezr.push(rule, {at = s.at, op = s.op}) end
  seen[key].v = v end

local function matches(row)
  for _, s in ipairs(rule) do
    local x = row[s.at]
    if x == "?" then return false end
    if s.op == "<=" and x > s.v then return false end
    if s.op == ">=" and x < s.v then return false end end
  return true end

-- 5. report
local function filter(rows)
  local out = {}
  for _, r in ipairs(rows) do
    if matches(r) then ezr.push(out, r) end end
  return out end

local function summary(label, rows)
  local line = ("%-22s %3d"):format(label, #rows)
  for _, c in ipairs(tbl.cols.y) do
    local mu = ezr.adds(ezr.map(rows, c.at)).mu
    line = line .. ("   mean %s %.1f"):format((c.name:gsub("[+-]$", "")), mu) end
  print(line) end

print(("Labels bought: %d.\n"):format(oracle.spent()))
print("Rule of thumb: look closer at a player if ALL of these hold:")
local json = {}
for _, s in ipairs(rule) do
  local name = tbl.cols.names[s.at]
  print(("  %s %s %s"):format(name, s.op, tostring(s.v)))
  ezr.push(json, ('["%s", "%s", %s]'):format(name, s.op, tostring(s.v))) end

print(("\n%d of all %d players pass the rule."):format(#filter(tbl.rows), #tbl.rows))
print("\nHow it looks on the labelled players:")
summary("all labelled", lab)
summary("labelled, pass rule", filter(lab))
print("\nCaution: the rule was fitted and checked on the same small sample, which leans")
print("toward promising players, so expect it to do worse on new reports.")
print('"Star" here means young and highly rated now; the data cannot show future growth.')

print('{"rule": [' .. table.concat(json, ", ") .. ']}')
