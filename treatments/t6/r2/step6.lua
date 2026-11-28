-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- Earlier steps are scripts, not modules: requiring them would rerun them and
-- spend their budget. So this reuses step4's recipe: ezr's acquirer spends all
-- 50 labels steering toward good (high OVR+, young) players, and Tree learns
-- what "good" looks like. With maxd=3, the path from the root to the best leaf
-- is a rule of at most 3 conditions that must all hold.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
ezr.the.maxd = 3                  -- at most 3 conditions on any path

local lab  = tbl:acquirer(50)
local tree = ezr.Tree(tbl, lab)
tree:show(tbl)

-- walk toward the best leaf; "<= v" for yes, ">= smallest seen" for no
local rule, t = {}, tree
while t.at do
  local c = tbl.cols.all[t.at]
  if t.yes.val <= t.no.val then
    rule[#rule+1] = {c.name, "<=", t.v, c.at}; t = t.yes
  else
    local lo = math.huge
    for _, r in ipairs(t.no.here.rows) do lo = math.min(lo, r[c.at]) end
    rule[#rule+1] = {c.name, ">=", lo, c.at}; t = t.no end end

local function holds(r)
  for _, c in ipairs(rule) do
    local x = r[c[4]]
    if c[2] == "<=" and not (x <= c[3]) then return false end
    if c[2] == ">=" and not (x >= c[3]) then return false end end
  return true end

-- demo: how many of the 1000 match, and how good the labelled matches are
local n = 0
for _, r in ipairs(tbl.rows) do if holds(r) then n = n + 1 end end
local inY, outY = ezr.Num(), ezr.Num()
for _, r in ipairs(lab) do (holds(r) and inY or outY):add(tbl:disty(r)) end

print(("\nlabels spent: %d"):format(oracle.spent()))
print("rule of thumb (all must hold):")
for _, c in ipairs(rule) do
  print(("  %s %s %s"):format(c[1], c[2], tostring(ezr.round(c[3])))) end
print(("players matching: %d of %d"):format(n, #tbl.rows))
print(("labelled matches: n=%d mean d2h %.2f   others: n=%d mean d2h %.2f"):format(
  inY.n, inY.mu, outY.n, outY.mu))
print("(d2h: 0 = best, i.e. high OVR+ and young)")

local out = {}
for k, c in ipairs(rule) do
  out[k] = ('["%s", "%s", %s]'):format(c[1], c[2], tostring(ezr.round(c[3]))) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
