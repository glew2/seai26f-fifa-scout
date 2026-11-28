-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A star here means high OVR+ and low Age-, i.e. a low ezr d2h.
-- Earlier steps are scripts, not modules: requiring them would run them and
-- spend the budget. So, as step1 and step4 do, spend the labels on ezr's
-- active learner and grow an ezr.Tree on them. The tree's depth is capped
-- at 3, so any root-to-leaf path is a rule with at most 3 conditions. The
-- rule is the path to the best leaf (lowest mean d2h, at least 5 players).
-- A "no" branch (x > v) becomes x >= the smallest x seen on that branch,
-- so every condition uses <= or >=.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
ezr.the.maxd = 3                      -- at most 3 conditions per path

local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end end

-- 1. active learning on the whole budget, then a shallow tree (as step4)
local lab  = tbl:acquirer(50)
local tree = ezr.Tree(tbl, lab)
print("Tree learned from the labelled players (depth <= 3):")
tree:show(tbl)
print(("\nLabels spent: %d"):format(oracle.spent()))

-- 2. every leaf, with the conditions on its path
local leaves = {}
local function walk(t, path)
  if not t.at then ezr.push(leaves, {t=t, path=path}); return end
  local name, lo = tbl.cols.all[t.at].name, math.huge
  for _, r in ipairs(t.no.here.rows) do
    if r[t.at] ~= "?" then lo = math.min(lo, r[t.at]) end end
  local yes, no = ezr.copy(path), ezr.copy(path)
  ezr.push(yes, {name, "<=", t.v, t.at})
  ezr.push(no,  {name, ">=", lo,  t.at})
  walk(t.yes, yes); walk(t.no, no) end
walk(tree, {})

local best
for _, l in ipairs(leaves) do
  if #l.t.here.rows >= 5 and (not best or l.t.mu < best.t.mu) then best = l end end
best = best or ezr.keysort(leaves, function(l) return l.t.mu end)[1]

-- 3. tidy: one condition per column and direction, keeping the tighter one
local rule, key = {}, {}
for _, c in ipairs(best.path) do
  local k = c[1] .. c[2]
  if not key[k] then key[k] = ezr.push(rule, c)
  elseif c[2] == "<=" then key[k][3] = math.min(key[k][3], c[3])
  else key[k][3] = math.max(key[k][3], c[3]) end end

local function fits(r)
  for _, c in ipairs(rule) do
    local x = r[c[4]]
    if c[2] == "<=" and not (x <= c[3]) then return false end
    if c[2] == ">=" and not (x >= c[3]) then return false end end
  return true end

print("\nRule of thumb (all must hold):")
for _, c in ipairs(rule) do print(("  %s %s %s"):format(c[1], c[2], ezr.show(c[3]))) end

-- 4. demo: how the rule splits the labelled players and the whole pool
local inY, outY = {ovr=ezr.Num(), age=ezr.Num(), d=ezr.Num()},
                  {ovr=ezr.Num(), age=ezr.Num(), d=ezr.Num()}
for _, r in ipairs(lab) do
  local s = fits(r) and inY or outY
  s.ovr:add(r[ovr]); s.age:add(r[age]); s.d:add(tbl:disty(r)) end
print("\nlabelled   n  meanOVR  meanAge  meanD2h")
for _, p in ipairs{{"fits", inY}, {"rest", outY}} do
  print(("%-8s %3d %8.2f %8.2f %8.3f"):format(
    p[1], p[2].ovr.n, p[2].ovr.mu, p[2].age.mu, p[2].d.mu)) end
local n = 0
for _, r in ipairs(tbl.rows) do if fits(r) then n = n + 1 end end
print(("\nPlayers in scout1000 matching the rule: %d of %d"):format(n, #tbl.rows))

local out = {}
for _, c in ipairs(rule) do
  out[#out+1] = ('["%s", "%s", %s]'):format(c[1], c[2], ezr.show(c[3])) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
