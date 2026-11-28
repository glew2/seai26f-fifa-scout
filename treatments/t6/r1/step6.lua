-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- Label 50 players by active learning (ezr acquirer, as in step1/step4),
-- grow an ezr Tree on distance-to-heaven (high OVR+, low Age-) limited
-- to depth 3, so every root-to-leaf path has at most 3 conditions. The
-- path to the best leaf is the rule. A tree "x > v" becomes "x >= w",
-- where w is the smallest value of x above v in the pool.
-- (Earlier steps are scripts that spend budget when required, so we
-- reuse ezr directly in the same style rather than requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
tbl.model = oracle.model
ezr.the.maxd = 3                                          -- <= 3 conditions

local lab  = tbl:acquirer(ezr.the.budget)                 -- 50 labels
local tree = ezr.Tree(tbl, lab)

print("Labelled players: " .. oracle.spent())
print("Tree learned from the labels (depth <= 3):")
tree:show(tbl)

-- the path to the best leaf (lowest mean d2h) is the rule
local best
local function walk(t, path)
  if not t.at then
    if not best or t.mu < best.mu then
      best = {mu = t.mu, n = #t.here.rows, path = path} end
    return end
  local c = tbl.cols.all[t.at]
  local function with(cond) local p = ezr.copy(path); p[#p+1] = cond; return p end
  walk(t.yes, with{c, "<=", t.v})
  local hi = math.huge
  for _, r in ipairs(tbl.rows) do
    local x = r[t.at]
    if x ~= "?" and x > t.v and x < hi then hi = x end end
  walk(t.no, with{c, ">=", hi == math.huge and t.v or hi})
end
walk(tree, {})

local function holds(r)
  for _, p in ipairs(best.path) do
    local x = r[p[1].at]
    if x == "?" then return false end
    if p[2] == "<=" and not (x <= p[3]) then return false end
    if p[2] == ">=" and not (x >= p[3]) then return false end end
  return true end

print("\nRule of thumb (all must hold):")
for _, p in ipairs(best.path) do
  print(("  %s %s %s"):format(p[1].name, p[2], tostring(p[3]))) end

-- demo: how many players match, and how good are the matched labels?
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end
local n = 0
for _, r in ipairs(tbl.rows) do if holds(r) then n = n + 1 end end
local inD, outD, inO, outO, inA, outA = ezr.Num(), ezr.Num(), ezr.Num(),
                                        ezr.Num(), ezr.Num(), ezr.Num()
for _, r in ipairs(lab) do
  local yes = holds(r)
  ;(yes and inD or outD):add(tbl:disty(r))
  ;(yes and inO or outO):add(r[ovr])
  ;(yes and inA or outA):add(r[age]) end

print(("\nPlayers in the pool matching the rule: %d of %d"):format(n, #tbl.rows))
print(("%-10s %4s %7s %7s %7s"):format("labelled", "n", "d2h", "OVR+", "Age-"))
print(("%-10s %4d %7.3f %7.1f %7.1f"):format("match", inD.n, inD.mu, inO.mu, inA.mu))
print(("%-10s %4d %7.3f %7.1f %7.1f"):format("no match", outD.n, outD.mu, outO.mu, outA.mu))

local parts = {}
for _, p in ipairs(best.path) do
  parts[#parts+1] = ('["%s", "%s", %s]'):format(p[1].name, p[2], tostring(p[3])) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
