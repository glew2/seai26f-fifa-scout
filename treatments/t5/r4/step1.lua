-- step1.lua: "Find me unusually good young players"
-- Spend at most 50 labels. Active learning (ezr acquirer) gets 40,
-- a tree learnt from those ranks the unlabelled players, and the
-- top 10 of that ranking get the last 10 labels. Players are scored
-- by distance to heaven: high OVR and low Age together.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local CHECK  = 10

ezr.srand(ezr.the.seed)

-- load the rows, remembering each row's 0-based data index
local rows, idx, header = {}, {}, nil
for r in ezr.csv(PATH) do
  if not header then header = r
  else
    rows[#rows+1] = r
    idx[r] = #rows - 1 end end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end
tbl.model = oracle.model
print(("loaded %d players, %d x columns, goals: %s"):format(
  #tbl.rows, #tbl.cols.x,
  table.concat(ezr.map(tbl.cols.y, function(c) return c.name end), ", ")))

-- 1. active learning: label BUDGET-CHECK players, steering toward good ones
local lab = tbl:acquirer(BUDGET - CHECK)
print(("acquired %d labels (oracle spent %d)"):format(#lab, oracle.spent()))

-- 2. learn a tree on those labels; rank the still-unlabelled players
local tree = ezr.Tree(tbl, lab)
print("\ntree learnt from labelled players:")
tree:show(tbl)

local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local pool = {}
for _, r in ipairs(tbl.rows) do
  if not seen[r] then pool[#pool+1] = r end end
pool = ezr.keysort(pool, function(r) return tree:leaf(tbl, r) end)

-- 3. buy labels for the most promising unlabelled players
local left = BUDGET - oracle.spent()
for j = 1, math.min(CHECK, left, #pool) do
  tbl:disty(pool[j])
  lab[#lab+1] = pool[j] end
assert(oracle.spent() <= BUDGET, "over budget")
print(("\ntotal labels spent: %d"):format(oracle.spent()))

-- 4. rank everyone labelled; best 10 are the picks
local best = ezr.keysort(lab, tbl:Y())
local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end
  if c.name == "Age-" then age = c.at end end

print("\nTop 10 unusually good young players (best first):")
print(("%4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
local picks = {}
for j = 1, math.min(10, #best) do
  local r = best[j]
  picks[#picks+1] = idx[r]
  print(("%4d %6d %5s %5s %6.3f"):format(
    j, idx[r], tostring(r[ovr]), tostring(r[age]), tbl:disty(r)))
end

local ys = ezr.adds(ezr.map(lab, function(r) return r[ovr] end))
local as = ezr.adds(ezr.map(lab, function(r) return r[age] end))
print(("\n(labelled sample: mean OVR %.1f, mean Age %.1f)"):format(ys.mu, as.mu))

local out = {}
for _, p in ipairs(picks) do out[#out+1] = tostring(p) end
print('{"picks": [' .. table.concat(out, ", ") .. ']}')
