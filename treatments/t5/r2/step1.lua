-- step1.lua: "Find me unusually good young players"
-- Active learning (ezr acquirer) spends most of the label budget,
-- a regression tree learnt from those labels ranks the unlabelled rest,
-- and the leftover budget checks the tree's top guesses.
-- Best = closest to heaven on both goals (high OVR+, low Age-).

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

-- load the data, remembering each row's 0-based row number
local rowNo, n = {}, -1
local src = ezr.csv(FILE)
local header = src()
local tbl = ezr.Tbl{header}
for row in src do
  n = n + 1
  rowNo[row] = n
  tbl:add(row)
end
tbl.model = oracle.model
print(("loaded %d players, %d free columns, goals: %s"):format(
  #tbl.rows, #tbl.cols.x,
  table.concat(ezr.map(tbl.cols.y, "name") and
    ezr.map(tbl.cols.y, function(c) return c.name end), ", ")))

-- 1. active learning: spend most of the budget
local reserve = 12
local lab = tbl:acquirer(BUDGET - reserve)
print(("acquirer labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

-- 2. tree from labels, ranks every unlabelled player
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local tree = ezr.Tree(tbl, lab)
print("\nregression tree on labelled players (d2h: 0 = best):")
tree:show(tbl)

local unl = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then unl[#unl+1] = r end end
unl = ezr.keysort(unl, function(r) return tree:leaf(tbl, r) end)

-- 3. spend the rest checking the tree's best guesses
local left = BUDGET - oracle.spent()
for j = 1, math.min(left, #unl) do
  local r = unl[j]
  tbl:disty(r)            -- buys the label
  seen[r] = true
  lab[#lab+1] = r
end
print(("\ntotal labels spent: %d of %d"):format(oracle.spent(), BUDGET))

-- 4. rank everything labelled; best first
local best = ezr.keysort(lab, tbl:Y())
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end
end

print("\ntop 10 unusually good young players:")
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local picks = {}
for j = 1, math.min(10, #best) do
  local r = best[j]
  picks[j] = rowNo[r]
  print(("%4d %6d %5s %5s %6.3f"):format(
    j, rowNo[r], tostring(r[ovr]), tostring(r[age]), tbl:disty(r)))
end

print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
