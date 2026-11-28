-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A "star" scores low on ezr's distance-to-heaven (disty, as in step1),
-- which rewards both high OVR+ and low Age-. Grow ezr's Tree on that
-- score, at most 3 levels deep, so the path to any leaf has at most 3
-- conditions. The tree only splits on x columns, so "Age-" is renamed
-- to "Age" in a copy of the table, which lets the rule use age. OVR+
-- stays a goal, so the rule can never test it. The rule is the path
-- to the best leaf.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local Y   = tbl:Y()

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c else age = c end end

-- same rows; "Age" (no "-") becomes an x column the tree may split on
local names = ezr.copy(tbl.cols.names)
names[age.at] = "Age"
local src = {names}
for _, r in ipairs(tbl.rows) do src[#src + 1] = r end
local t2 = ezr.Tbl(src)

ezr.the.maxd, ezr.the.leaf = 3, 25         -- <=3 conditions, sturdy leaves
local tree = ezr.Tree(t2, t2.rows, Y)

-- path to the best leaf (lowest mean d2h)
local best
local function walk(t, path)
  if not t.at then
    if not best or t.mu < best.mu then
      best = {mu = t.mu, path = path, n = #t.here.rows} end
    return end
  local name, lo = tbl.cols.names[t.at], math.huge
  for _, r in ipairs(t.no.here.rows) do lo = math.min(lo, r[t.at]) end
  local yes, no = ezr.copy(path), ezr.copy(path)
  ezr.push(yes, {name, "<=", t.v})
  ezr.push(no,  {name, ">=", lo})
  walk(t.yes, yes)
  walk(t.no, no)
end
walk(tree, {})

-- check the rule by hand-application on every player
local function holds(r)
  for _, c in ipairs(best.path) do
    local v = r[tbl.cols.all[ezr.map(tbl.cols.names, function(s) return s end)
                and 0 or 0] or 0]
  end
  for _, c in ipairs(best.path) do
    local at
    for j, s in ipairs(tbl.cols.names) do if s == c[1] then at = j end end
    if c[2] == "<=" and not (r[at] <= c[3]) then return false end
    if c[2] == ">=" and not (r[at] >= c[3]) then return false end end
  return true end

local hit, all = {ovr = ezr.Num(), age = ezr.Num(), d = ezr.Num()},
                 {ovr = ezr.Num(), age = ezr.Num(), d = ezr.Num()}
for _, r in ipairs(tbl.rows) do
  for _, s in ipairs(holds(r) and {hit, all} or {all}) do
    s.ovr:add(r[ovr.at]); s.age:add(r[age.at]); s.d:add(Y(r)) end end

print("Rule of thumb (all must hold):")
for _, c in ipairs(best.path) do
  print(("  %-20s %s %s"):format(c[1], c[2], ezr.show(c[3]))) end
print(("%10s %5s %7s %7s %6s"):format("", "n", "meanOVR", "meanAge", "d2h"))
for _, p in ipairs{{"matched", hit}, {"everyone", all}} do
  local s = p[2]
  print(("%10s %5d %7.1f %7.1f %6.3f"):format(
    p[1], s.ovr.n, s.ovr:mid(), s.age:mid(), s.d:mid())) end

local out = {}
for k, c in ipairs(best.path) do
  out[k] = ('["%s", "%s", %s]'):format(c[1], c[2], ezr.show(c[3])) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
