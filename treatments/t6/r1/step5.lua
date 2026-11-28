-- step5.lua: "Why are the low-rated players low-rated?"
-- Buy OVR+ for 50 players chosen at random, as in step2. Then explain
-- the ratings in two ways. First, grow an ezr Tree on OVR+ so the scout
-- can read the splits. Second, compare the bottom third (the low-rated
-- players) with everyone else, one free stat at a time, using ezr's
-- cohen effect size. The stats where the low-rated players fall
-- furthest behind are the ones most to blame.
-- (Earlier steps are scripts that spend budget when required, so we
-- reuse ezr directly in the same style rather than requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
local ovr
for _, c in ipairs(tbl.cols.y) do if c.name == "OVR+" then ovr = c.at end end

-- label a random, spread-out sample of 50 players (as in step2)
local ids = {}
for j = 0, #tbl.rows - 1 do ids[#ids+1] = j end
local lab = {}
for _, j in ipairs(ezr.some(ids, ezr.the.budget)) do
  local r, y = tbl.rows[j+1], oracle.label(j)
  for _, c in ipairs(tbl.cols.y) do r[c.at] = y[c.name] end
  lab[#lab+1] = r end

local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(tbl, lab, Y)
print("Labelled players: " .. oracle.spent())
print("Tree on OVR+ (lower mu = lower rating, shown first):")
tree:show(tbl)

-- low-rated = bottom third of the labelled players by OVR+
lab = ezr.keysort(lab, Y)
local cut = math.floor(#lab / 3)
local low, rest = ezr.slice(lab, 1, cut), ezr.slice(lab, cut + 1)
print(("\nLow-rated players: OVR+ <= %s (n=%d), rest n=%d"):format(
  tostring(lab[cut][ovr]), #low, #rest))

-- per stat: how far behind are the low-rated players?
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local a = ezr.sorted(ezr.map(low,  c.at))
  local b = ezr.sorted(ezr.map(rest, c.at))
  local ma, mb = ezr.adds(a).mu, ezr.adds(b).mu
  if ma < mb then
    blame[#blame+1] = {name=c.name, d=ezr.cohen(a, b), lo=ma, hi=mb,
                       same=ezr.same(a, b)} end end
blame = ezr.keysort(blame, function(x) return -x.d end)

print(("\n%-20s %7s %7s %6s %s"):format("stat", "lowMean", "restMu", "cohen", "verdict"))
for k = 1, math.min(10, #blame) do
  local x = blame[k]
  print(("%-20s %7.1f %7.1f %6.2f %s"):format(x.name, x.lo, x.hi, x.d,
    x.same and "same" or "different")) end

local names = {}
for k = 1, math.min(3, #blame) do names[#names+1] = '"' .. blame[k].name .. '"' end
print("\nAnswer: low-rated players are held back most by " ..
      table.concat(names, ", ") .. ".")
print('{"stats": [' .. table.concat(names, ", ") .. ']}')
