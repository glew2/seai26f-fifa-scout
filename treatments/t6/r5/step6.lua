-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So, like step1/step4, this file calls ezr directly:
-- spend all 50 labels on ezr's active learner, then grow ezr's Tree with
-- depth capped at 3. The best leaf (lowest mean distance to heaven: high
-- OVR+, low Age-) has a path of at most 3 tests. That path is the rule.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local BUDGET = 50
ezr.the.maxd = 3                       -- at most 3 conditions

-- 1. active learning (as in step4), then a shallow tree on the labels
local lab  = tbl:acquirer(BUDGET)
local tree = ezr.Tree(tbl, lab)

-- 2. best leaf with enough support, and the path that reaches it
local best
local function walk(t, path)
  if not t.at then
    if #t.here.rows >= ezr.the.leaf and (not best or t.mu < best.mu) then
      best = {mu = t.mu, path = path, here = t.here} end
    return end
  local c = tbl.cols.all[t.at]
  local up                              -- "x > v" as "x >= next value"
  for _, r in ipairs(tbl.rows) do
    local x = r[c.at]
    if x ~= "?" and x > t.v and (not up or x < up) then up = x end end
  local yes, no = ezr.copy(path), ezr.copy(path)
  yes[#yes+1] = {c, "<=", t.v}
  no[#no+1]   = {c, ">=", up or t.v}
  walk(t.yes, yes)
  walk(t.no, no) end
walk(tree, {})

local function holds(r)
  for _, p in ipairs(best.path) do
    local x = r[p[1].at]
    if x == "?" then return false end
    if p[2] == "<=" and x > p[3] then return false end
    if p[2] == ">=" and x < p[3] then return false end end
  return true end

-- 3. report: rule, and how it splits the labelled players
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end
local function summary(rows)
  return ezr.adds(ezr.map(rows, ovr)), ezr.adds(ezr.map(rows, age)),
         ezr.adds(ezr.map(rows, tbl:Y())) end
local inn, out = {}, {}
for _, r in ipairs(lab) do
  if holds(r) then inn[#inn+1] = r else out[#out+1] = r end end
local hits = 0
for _, r in ipairs(tbl.rows) do if holds(r) then hits = hits + 1 end end

print(("labels spent: %d"):format(oracle.spent()))
print("Rule of thumb (all must hold):")
local json = {}
for _, p in ipairs(best.path) do
  local v = ezr.round(p[3])
  print(("  %s %s %s"):format(p[1].name, p[2], tostring(v)))
  json[#json+1] = ('["%s", "%s", %s]'):format(p[1].name, p[2], tostring(v)) end
print("group           n   mean OVR+  mean Age-  mean d2h")
for _, g in ipairs{{"rule holds", inn}, {"rule fails", out}} do
  if #g[2] > 0 then
    local o, a, d = summary(g[2])
    print(("%-12s %4d   %8.2f   %8.2f   %7.3f"):format(
          g[1], #g[2], o.mu, a.mu, d.mu)) end end
print(("players in scout1000 matching the rule: %d of %d"):format(
      hits, #tbl.rows))
print('{"rule": [' .. table.concat(json, ", ") .. ']}')
