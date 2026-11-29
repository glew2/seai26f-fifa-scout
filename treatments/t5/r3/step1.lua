-- step1.lua : "Find me unusually good young players"
-- Strategy: active learning over the free columns (ezr acquirer),
-- then a regression tree on the labelled rows ranks the unlabelled
-- ones; the tree's top guesses get labelled too. Final picks are the
-- best labelled players by distance-to-heaven (high OVR, low Age).
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local CHECK  = 10

ezr.srand(ezr.the.seed)

-- load rows; remember each row's 0-based data index
local src, header, rows, idx = ezr.csv(PATH), nil, {}, {}
header = src()
for r in src do
  rows[#rows+1] = r
  idx[r] = #rows - 1
end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end

-- goals come from the oracle, keyed by row number
tbl.model = true
tbl.label = function(self, row)
  local g = oracle.label(idx[row])
  for _, y in ipairs(self.cols.y) do
    row[y.at] = y:add(g[y.name])
  end
  return row
end

local function labelled(r) return r[tbl.cols.y[1].at] ~= "?" end

-- 1) active learning: spend most of the budget
local lab = tbl:acquirer(BUDGET - CHECK)
print(("acquired %d labels"):format(oracle.spent()))

-- 2) tree on labelled rows, rank the unlabelled pool
local tree = ezr.Tree(tbl, lab)
print("\nTree learned from labelled players (d2h: 0 = best):")
tree:show(tbl)

local pool = {}
for _, r in ipairs(rows) do
  if not labelled(r) then pool[#pool+1] = r end
end
local guesses = ezr.keysort(pool, function(r) return tree:leaf(tbl, r) end)
local left = BUDGET - oracle.spent()
for j = 1, math.min(left, #guesses) do
  tbl:disty(guesses[j])           -- buys the label
  lab[#lab+1] = guesses[j]
end
print(("\ntotal labels spent: %d"):format(oracle.spent()))

-- 3) final ranking over everything labelled
local all = {}
for _, r in ipairs(rows) do
  if labelled(r) then all[#all+1] = r end
end
local best = ezr.keysort(all, tbl:Y())

local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at else age = y.at end
end

print("\nTop 10 unusually good young players:")
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local picks = {}
for j = 1, math.min(10, #best) do
  local r = best[j]
  picks[#picks+1] = idx[r]
  print(("%4d %6d %5s %5s %6.3f"):format(j, idx[r],
        ezr.show(r[ovr]), ezr.show(r[age]), tbl:disty(r)))
end

local strs = {}
for _, p in ipairs(picks) do strs[#strs+1] = tostring(p) end
print('{"picks": [' .. table.concat(strs, ", ") .. ']}')
