-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- Label 50 rows by ezr's active learner (as in step1/step6), then keep
-- the labelled players that no other labelled player beats on both goals
-- (higher-or-equal OVR+ AND lower-or-equal Age-, strictly better on one).
-- That Pareto front is the trade-off list, printed best OVR+ first.
-- Earlier steps are scripts that spend labels when run, so we reuse their
-- recipe (load + ezr's acquirer) rather than require them.
-- Total spend: 50 labels.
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

-- 2. Pareto front over the labelled rows
local function dominates(a, b)
  local ao, aa, bo, ba = a[ovr.at], a[age.at], b[ovr.at], b[age.at]
  return ao >= bo and aa <= ba and (ao > bo or aa < ba) end
local front = {}
for _, r in ipairs(lab) do
  local beaten = false
  for _, z in ipairs(lab) do
    if z ~= r and dominates(z, r) then beaten = true; break end end
  if not beaten then ezr.push(front, r) end end
front = ezr.keysort(front, function(r) return -r[ovr.at] end)

-- 3. report
print(("labels spent: %d   trade-off front: %d of %d labelled players")
      :format(oracle.spent(), #front, #lab))
print(("\n%5s %6s %6s %6s"):format("row", ovr.name, age.name, "d2h"))
local out = {}
for _, r in ipairs(front) do
  ezr.push(out, idx[r])
  print(("%5d %6s %6s %6.3f"):format(idx[r], ezr.show(r[ovr.at]),
        ezr.show(r[age.at]), tbl:disty(r))) end
print('{"front": [' .. table.concat(out, ", ") .. ']}')
