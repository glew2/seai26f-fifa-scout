-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Skill moves is free to read; OVR+ costs a label. Buy OVR+ for 25 random
-- low-skill (1-2 star) and 25 random high-skill (4-5 star) players, then
-- compare the two samples with ezr's own stats (cohen, cliffs, ks via
-- `same`). Verdict "yes" if the high group's median is higher AND the
-- groups are not statistically the same. Total spend: 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, BUDGET = "../../../data/scout1000.csv", 50

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
local ovr = tbl.cols.y[1]
local sm
for _, c in ipairs(tbl.cols.x) do if c.name == "Skill moves" then sm = c end end

-- 1. split the pool on the free column
local lo, hi = {}, {}
for _, r in ipairs(rows) do
  local s = r[sm.at]
  if s ~= "?" then
    if s <= 2 then ezr.push(lo, r) elseif s >= 4 then ezr.push(hi, r) end end end

-- 2. buy OVR+ for a random half-budget from each group
ezr.srand(ezr.the.seed)
local function buy(group)
  local out = {}
  for _, r in ipairs(ezr.some(group, BUDGET / 2)) do
    ezr.push(out, oracle.label(idx[r])["OVR+"]) end
  return ezr.sorted(out) end
local los, his = buy(lo), buy(hi)

-- 3. compare with ezr's stats
local function mid(t) return t[math.floor(#t / 2) + 1] end
print(("pool sizes: low(1-2)=%d high(4-5)=%d"):format(#lo, #hi))
print(("%-12s %4s %6s %6s"):format("group", "n", "median", "mean"))
print(("%-12s %4d %6s %6.1f"):format("skill 1-2", #los, ezr.show(mid(los)), ezr.adds(los).mu))
print(("%-12s %4d %6s %6.1f"):format("skill 4-5", #his, ezr.show(mid(his)), ezr.adds(his).mu))
print(("cohen d=%.2f  cliffs delta=%.2f  ks=%.2f"):format(
  ezr.cohen(los, his), ezr.cliffs(his, los), ezr.ks(los, his)))
local same = ezr.same(los, his)
print("statistically same? " .. tostring(same))
print("labels spent: " .. oracle.spent())

local yes = (not same) and mid(his) > mid(los)
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
