-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- Spend the 50-label budget with ezr's active learner (as in step1/step4),
-- grow an ezr Tree on distance-to-heaven (high OVR, low Age) only 3 levels
-- deep, and read off the path to its best leaf: at most 3 conditions on free
-- columns. The "no" side of a cut (x > v) becomes x >= (smallest such x seen).
-- The rule is then applied by hand to all 1,000 players.
-- (Earlier steps are scripts that spend their own labels, so ezr is reused.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local lab = t:acquirer(50)               -- 50 labels, best first
ezr.the.maxd = 3                         -- path to a leaf = at most 3 conditions
local tree = ezr.Tree(t, lab)
tree:show(t)
print(("\nlabels spent: %d"):format(oracle.spent()))

-- path to the best leaf (lowest mean d2h)
local best
local function walk(n, path)
  if not n.at then
    if not best or n.mu < best.mu then best = {mu=n.mu, n=#n.here.rows, path=path} end
    return end
  local name = t.cols.all[n.at].name
  local lo = math.huge
  for _, r in ipairs(n.no.here.rows) do lo = math.min(lo, r[n.at]) end
  local function ext(c) local p = ezr.copy(path); p[#p+1] = c; return p end
  walk(n.yes, ext{name, "<=", n.v, n.at})
  walk(n.no,  ext{name, ">=", lo,  n.at}) end
walk(tree, {})

-- merge repeats on the same column and direction, keeping the tighter one
local rule, seen = {}, {}
for _, c in ipairs(best.path) do
  local k = c[1] .. c[2]
  if seen[k] then
    local o = seen[k]
    o[3] = c[2] == "<=" and math.min(o[3], c[3]) or math.max(o[3], c[3])
  else seen[k] = c; rule[#rule+1] = c end end
for _, c in ipairs(rule) do
  c[3] = c[2] == ">=" and math.floor(c[3]*100)/100 or ezr.round(c[3], 2) end

local function holds(r)
  for _, c in ipairs(rule) do
    local x = r[c[4]]
    if c[2] == "<=" and not (x <= c[3]) then return false end
    if c[2] == ">=" and not (x >= c[3]) then return false end end
  return true end

print("\nrule of thumb (all must hold):")
for _, c in ipairs(rule) do print(("  %s %s %s"):format(c[1], c[2], tostring(c[3]))) end
print(("best leaf: n=%d mean d2h %.3f"):format(best.n, best.mu))

-- demo: apply the rule to every player; check it on the labelled ones
local hits, yes, no = 0, ezr.Num(), ezr.Num()
for _, r in ipairs(t.rows) do if holds(r) then hits = hits + 1 end end
for _, r in ipairs(lab) do (holds(r) and yes or no):add(t:disty(r)) end
print(("matches %d of %d players"):format(hits, #t.rows))
print(("labelled: rule-true n=%d mean d2h %.3f | rule-false n=%d mean d2h %.3f"):format(
      yes.n, yes.mu, no.n, no.mu))

local out = {}
for _, c in ipairs(rule) do
  out[#out+1] = ('["%s", "%s", %s]'):format(c[1], c[2], tostring(c[3])) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
