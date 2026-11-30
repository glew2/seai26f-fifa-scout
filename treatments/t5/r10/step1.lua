-- step1.lua: "Find me unusually good young players"
-- Active learning with ezr: spend 40 labels exploring the
-- pool (acquirer), grow a tree on those labels, use the tree
-- to rank every unlabelled player, buy the top 10 guesses,
-- then report the 10 best labelled players (high OVR, low Age).
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local CHECK  = 10

ezr.srand(ezr.the.seed)

-- load the data, remembering each row's 0-based row number
local src    = ezr.csv(PATH)
local header = src()
local tbl    = ezr.Tbl{header}
local idx    = {}
local k      = 0
for row in src do
  tbl:add(row)
  idx[row] = k
  k = k + 1
end
print(("loaded %d players, %d x-cols, %d goals"):format(
  #tbl.rows, #tbl.cols.x, #tbl.cols.y))

-- labels come from the oracle by row number
tbl.model = function() error("unexpected model call") end
tbl.label = function(i, row)
  local g = oracle.label(idx[row])
  for _, y in ipairs(i.cols.y) do
    row[y.at] = y:add(g[y.name])
  end
  return row
end

-- phase 1: explore with the acquirer
local lab = tbl:acquirer(BUDGET - CHECK)
print(("phase 1: acquirer labelled %d players (spent %d)"):format(
  #lab, oracle.spent()))

-- phase 2: tree on labelled rows, rank the rest, buy the top guesses
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local tree = ezr.Tree(tbl, lab)
print("\ntree learned from labelled players:")
tree:show(tbl)

local rest = {}
for _, r in ipairs(tbl.rows) do
  if not seen[r] then rest[#rest + 1] = r end
end
local guess = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)
local left  = BUDGET - oracle.spent()
for j = 1, math.min(left, #guess) do
  local r = guess[j]
  tbl:label(r)
  seen[r] = true
  lab[#lab + 1] = r
end
print(("\nphase 2: labelled tree's top guesses (spent %d of %d)"):format(
  oracle.spent(), BUDGET))

-- final: best labelled players by distance to heaven
local Y = tbl:Y()
local best = ezr.keysort(lab, Y)
local ovr, age
for _, y in ipairs(tbl.cols.y) do
  if y.name == "OVR+" then ovr = y.at end
  if y.name == "Age-" then age = y.at end
end

print("\nunusually good young players (best first):")
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local picks = {}
for j = 1, math.min(10, #best) do
  local r = best[j]
  picks[#picks + 1] = idx[r]
  print(("%4d %6d %5s %5s %6.3f"):format(
    j, idx[r], tostring(r[ovr]), tostring(r[age]), Y(r)))
end
print(("labels spent: %d"):format(oracle.spent()))

local parts = {}
for _, p in ipairs(picks) do parts[#parts + 1] = tostring(p) end
print('{"picks": [' .. table.concat(parts, ", ") .. ']}')
