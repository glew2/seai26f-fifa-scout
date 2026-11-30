-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- As in step1/step4: ezr's acquirer labels players and an ezr tree learns each
-- player's distance to heaven (d2h: high OVR, young age). The tree is kept to
-- depth 3, so the path to its best leaf gives at most 3 conditions, all of
-- which must hold. A "yes" branch (col <= v) stays as "<= v". A "no" branch
-- (col > v) becomes ">= the smallest value seen on that side", so every
-- condition is a plain <= or >= that a scout can check by hand.
-- (Earlier steps run on require, so their few lines are repeated here.)
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET = 50
ezr.the.maxd = 3                                 -- at most 3 conditions

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

-- 1. explore and learn (as in step1/step4)
local lab  = t:acquirer(BUDGET)
local tree = ezr.Tree(t, lab)

-- 2. find the best leaf (lowest mean d2h) and the path to it
local best
local function walk(node, path)
  if not node.at then
    if #node.here.rows >= ezr.the.leaf and (not best or node.mu < best.mu) then
      best = {mu=node.mu, path=path, n=#node.here.rows} end
    return end
  local c = t.cols.all[node.at]
  local lo = math.huge
  for _, r in ipairs(node.no.here.rows) do lo = math.min(lo, r[node.at]) end
  local yes, no = ezr.copy(path), ezr.copy(path)
  ezr.push(yes, {c.name, "<=", node.v, node.at})
  ezr.push(no,  {c.name, ">=", lo,     node.at})
  walk(node.yes, yes)
  walk(node.no,  no)
end
walk(tree, {})
local rule = best.path

-- 3. demo: who passes the rule, and how good are they?
local function passes(r)
  for _, c in ipairs(rule) do
    local x = r[c[4]]
    if c[2] == "<=" and not (x <= c[3]) then return false end
    if c[2] == ">=" and not (x >= c[3]) then return false end
  end
  return true
end
local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end

local inO, inA, outO, outA = ezr.Num(), ezr.Num(), ezr.Num(), ezr.Num()
for _, r in ipairs(lab) do
  if passes(r) then inO:add(r[ovr]); inA:add(r[age])
  else outO:add(r[ovr]); outA:add(r[age]) end
end
local hits = 0
for _, r in ipairs(t.rows) do if passes(r) then hits = hits + 1 end end

print(("labels spent: %d"):format(oracle.spent()))
print("\ntree on d2h (labelled players):")
tree:show(t)
print("\nrule of thumb (all must hold):")
for _, c in ipairs(rule) do
  print(("  %s %s %s"):format(c[1], c[2], ezr.show(c[3]))) end
print(("players passing the rule: %d of %d"):format(hits, #t.rows))
print(("%-22s %4s %7s %7s"):format("labelled players", "n", "OVR", "Age"))
print(("%-22s %4d %7.1f %7.1f"):format("pass rule", inO.n, inO.mu, inA.mu))
print(("%-22s %4d %7.1f %7.1f"):format("fail rule", outO.n, outO.mu, outA.mu))

local out = {}
for _, c in ipairs(rule) do
  out[#out + 1] = ('["%s", "%s", %s]'):format(c[1], c[2], ezr.show(c[3])) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
