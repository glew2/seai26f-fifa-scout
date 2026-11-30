-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- Label 50 rows by ezr's active learner (as in step1), grow ezr's Tree
-- on them with depth capped at 3 (so any root-to-leaf path has at most
-- 3 conditions), then report the path to the best leaf (lowest mean
-- d2h: high OVR+, low Age-) as the rule. A "no" branch (col > v) is
-- written as col >= (smallest value seen on that side), so the rule
-- holds exactly on the labelled rows. Total spend: 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, BUDGET = "../../../data/scout1000.csv", 50

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
tbl.model = oracle.model
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

-- 1. active learning on the whole pool (as in step1)
ezr.srand(ezr.the.seed)
local lab = tbl:acquirer(BUDGET)

-- 2. shallow tree on the labels: depth 3 => at most 3 conditions
ezr.the.maxd = 3
local t = ezr.Tree(tbl, lab)
t:show(tbl)

-- 3. path to the best leaf becomes the rule
local best
local function walk(n, path)
  if not n.at then
    if #n.here.rows >= ezr.the.leaf and (not best or n.mu < best.mu) then
      best = {mu=n.mu, path=path, n=#n.here.rows} end
    return end
  local c, lo = tbl.cols.all[n.at], math.huge
  for _, r in ipairs(n.no.here.rows) do
    if r[c.at] ~= "?" and r[c.at] < lo then lo = r[c.at] end end
  local function add(cond) local p = ezr.copy(path); p[#p+1] = cond; return p end
  walk(n.yes, add{c.name, "<=", n.v})
  walk(n.no,  add{c.name, ">=", lo})
end
walk(t, {})

-- 4. demo: apply the rule by hand to every player
local function holds(r)
  for _, cond in ipairs(best.path) do
    local c
    for _, x in ipairs(tbl.cols.x) do if x.name == cond[1] then c = x end end
    local v = r[c.at]
    if v == "?" then return false end
    if cond[2] == "<=" and not (v <= cond[3]) then return false end
    if cond[2] == ">=" and not (v >= cond[3]) then return false end end
  return true end

local inLab, outLab, nAll = {}, {}, 0
for _, r in ipairs(rows) do if holds(r) then nAll = nAll + 1 end end
for _, r in ipairs(lab) do ezr.push(holds(r) and inLab or outLab, r) end
local function means(rs)
  if #rs == 0 then return "-", "-" end
  return ("%.1f"):format(ezr.adds(ezr.map(rs, ovr.at)).mu),
         ("%.1f"):format(ezr.adds(ezr.map(rs, age.at)).mu) end

print("\nrule of thumb (all must hold):")
for _, cond in ipairs(best.path) do
  print(("  %s %s %s"):format(cond[1], cond[2], ezr.show(cond[3]))) end
print(("\n%-22s %5s %6s %6s"):format("labelled players", "n", ovr.name, age.name))
local a1, a2 = means(inLab)
local b1, b2 = means(outLab)
print(("%-22s %5d %6s %6s"):format("rule holds", #inLab, a1, a2))
print(("%-22s %5d %6s %6s"):format("rule fails", #outLab, b1, b2))
print(("rule picks %d of %d players in the pool"):format(nAll, #rows))
print("labels spent: " .. oracle.spent())

local out = {}
for _, cond in ipairs(best.path) do
  ezr.push(out, ('["%s", "%s", %s]'):format(cond[1], cond[2], ezr.show(cond[3]))) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
