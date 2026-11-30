-- step10.lua: "Does our scouting method beat just picking players at random?"
-- A run may label only 50 players, so each side gets 25. Ours is step1's method
-- (active learning, then a tree picks more). Random labels 25 players blindly.
-- Each side keeps its best 10 by d2h (high OVR+, low Age-).
-- (step1 is a script with a fixed 50-label budget, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

local id = {}
for n, row in ipairs(tbl.rows) do id[row] = n - 1 end

-- our method: 20 labels by active learning, 5 on the tree's best guesses
local ours = tbl:acquirer(20)
local seen = {}
for _, row in ipairs(ours) do seen[row] = true end
local tree = ezr.Tree(tbl, ours)
local rest = {}
for _, row in ipairs(tbl.rows) do
  if not seen[row] then ezr.push(rest, row) end end
rest = ezr.keysort(rest, function(r) return tree:leaf(tbl, r) end)
for _, row in ipairs(ezr.slice(rest, 1, 25 - #ours)) do
  tbl:label(row)
  ezr.push(ours, row) end

-- the rival: 25 players picked at random
local random = ezr.some(tbl.rows, 25)
for _, row in ipairs(random) do tbl:disty(row) end

-- score both only now, so they are measured on the same scale
local function report(name, rows)
  local best = ezr.slice(ezr.keysort(rows, tbl:Y()), 1, 10)
  local ds = ezr.map(best, tbl:Y())
  local o = ezr.adds(ezr.map(best, function(r) return r[ovr.at] end))
  local a = ezr.adds(ezr.map(best, function(r) return r[age.at] end))
  print(("%-12s best 10: mean OVR %.1f, mean age %.1f, mean d2h %.3f")
        :format(name, o:mid(), a:mid(), ezr.adds(ds):mid()))
  return best, ds end

print("Our method against random picking, 25 labels each (lower d2h is better)\n")
local best,  a = report("Our method", ours)
local _,     b = report("Random", random)

local gap = ezr.adds(b):mid() - ezr.adds(a):mid()
local cohen, cliffs, ks = ezr.cohen(a, b), ezr.cliffs(a, b), ezr.ks(a, b)
local yes = gap > 0 and cohen > 0.35 and cliffs > 0.195 and ks > 1.36

print(("\nd2h advantage to our method: %.3f"):format(gap))
print(("Cohen's d %.2f (> 0.35), Cliff's delta %.2f (> 0.195), KS %.2f (> 1.36)")
      :format(cohen, cliffs, ks))
print(("\n%s (%d labels spent)"):format(
  yes and "Yes: our method's picks are clearly better than random picking's."
       or "No: this trial does not show our method clearly beating random picking.",
  oracle.spent()))
print("This is one trial with a small budget; another random seed could differ.")

print("\nOur 10 picks:")
print("  row  OVR  Age")
local picks = {}
for _, row in ipairs(best) do
  ezr.push(picks, id[row])
  print(("%5d %4d %4d"):format(id[row], row[ovr.at], row[age.at])) end

print(('{"verdict": "%s", "picks": [%s]}')
      :format(yes and "yes" or "no", table.concat(picks, ", ")))
