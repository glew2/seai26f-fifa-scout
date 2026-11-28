-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Run step1's method on a smaller share of the 50-label budget: 20 labels
-- by active learning (ezr acquirer), an ezr Tree on those labels to rank
-- the unlabelled players, then buy that ranking's top 10. The method's 10
-- picks are its 10 best labelled players. The baseline buys 20 players
-- picked at random from those the method never touched. Both groups are
-- scored by d2h (distance to heaven: high OVR+, low Age-). ezr's ranks
-- (cohen+cliffs+ks) then says whether the method is really better.
-- (Earlier steps are scripts that spend budget when run, so we reuse ezr
-- directly in the same style instead of requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows, idx = {}, {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
for j = 2, #rows do idx[rows[j]] = j - 2 end
tbl.model = oracle.model

-- the method (step1, scaled down): 20 acquired + 10 tree-picked labels
local check, nRand = 10, 20
local lab  = tbl:acquirer(ezr.the.budget - nRand - check)  -- 20 labels
local tree = ezr.Tree(tbl, lab)
local seen, rest = {}, {}
for _, r in ipairs(lab) do seen[r] = true end
for _, r in ipairs(tbl.rows) do if not seen[r] then rest[#rest+1] = r end end
for _, r in ipairs(ezr.slice(ezr.keysort(rest,
                   function(r) return tree:leaf(tbl, r) end), 1, check)) do
  tbl:disty(r); seen[r] = true; lab[#lab+1] = r end       -- 10 more labels

-- the baseline: 20 players picked at random from the untouched pool
local pool = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then pool[#pool+1] = r end end
local rnd = ezr.some(pool, nRand)
for _, r in ipairs(rnd) do tbl:disty(r) end              -- 20 labels

-- score everything only now, once all labels have set the goal norms
local picks = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)
local mY = ezr.map(picks, tbl:Y())
local rY = ezr.map(rnd,   tbl:Y())
local rk = ezr.ranks({method = mY, random = rY})          -- smaller d2h wins
local m, r = ezr.adds(mY), ezr.adds(rY)
local yes = rk.ranks.method == 0 and rk.ranks.random > 0 and m.mu < r.mu

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at else age = c.at end end
local function means(t)
  return ezr.adds(ezr.map(t, ovr)).mu, ezr.adds(ezr.map(t, age)).mu end

print("Labelled players: " .. oracle.spent() ..
      " (30 for the method, 20 for the random baseline)")
print(("\n%-8s %4s %7s %7s %7s %5s"):format("group", "n", "d2h", "OVR+", "Age-", "rank"))
local mo, ma = means(picks)
local ro, ra = means(rnd)
print(("%-8s %4d %7.3f %7.1f %7.1f %5d"):format("method", m.n, m.mu, mo, ma, rk.ranks.method))
print(("%-8s %4d %7.3f %7.1f %7.1f %5d"):format("random", r.n, r.mu, ro, ra, rk.ranks.random))
local ms, rs = ezr.sorted(mY), ezr.sorted(rY)
print(("cohen %.2f  cliffs %.2f  ks %.2f"):format(
  ezr.cohen(ms, rs), ezr.cliffs(ms, rs), ezr.ks(ms, rs)))

print("\nMethod's 10 picks (best first):")
print(("%5s %6s %5s %6s"):format("row", "OVR+", "Age-", "d2h"))
local ids = {}
for _, p in ipairs(picks) do
  ids[#ids+1] = idx[p]
  print(("%5d %6s %5s %6.3f"):format(idx[p], tostring(p[ovr]),
        tostring(p[age]), tbl:disty(p))) end

print(yes and "\nAnswer: yes, the method's picks are clearly better than random picks."
          or  "\nAnswer: no clear evidence the method beats random picking.")
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
      table.concat(ids, ", ") .. ']}')
