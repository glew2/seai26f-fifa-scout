-- step10.lua: "Does our scouting method beat just picking players at random?"
-- A fair duel on one 50-label budget, split evenly.
--   * Method (step1's recipe at half size): ezr's active learner labels
--     15 rows. A tree grown on them ranks the unlabelled rows, and the
--     top 10 of that ranking are bought (25 labels in all).
--   * Random: 25 random players from the rest of the pool are bought.
-- Each side keeps its best 10 by distance to heaven (d2h: high OVR+,
-- low Age-). All d2h values are scored at the end, on the same goal
-- statistics.
-- Verdict "yes" if the method's median d2h is lower (better) AND ezr's
-- `same` (cohen + cliffs + ks) says the two samples differ.
-- Earlier steps spend labels when run, so their recipe is repeated
-- here instead of being required. Total spend: 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, HALF, CHECK, PICK = "../../../data/scout1000.csv", 25, 10, 10

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
tbl.model = oracle.model
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

-- 1. method: active learning, then tree-ranked checks (as in step1)
ezr.srand(ezr.the.seed)
local lab = tbl:acquirer(HALF - CHECK)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local t = ezr.Tree(tbl, lab)
local rest = {}
for _, r in ipairs(rows) do if not seen[r] then ezr.push(rest, r) end end
local guess = function(r) return t:leaf(tbl, r) end
for _, r in ipairs(ezr.slice(ezr.keysort(rest, guess), 1, CHECK)) do
  seen[r] = true; ezr.push(lab, r) end
for _, r in ipairs(lab) do tbl:disty(r) end      -- buys the checks

-- 2. random: same number of labels, drawn from the rest of the pool
local pool = {}
for _, r in ipairs(rows) do if not seen[r] then ezr.push(pool, r) end end
local rnd = ezr.some(pool, HALF)
for _, r in ipairs(rnd) do tbl:disty(r) end      -- buys them

-- 3. each side's best 10, scored on the final goal statistics
local Y = tbl:Y()
local mine   = ezr.slice(ezr.keysort(lab, Y), 1, PICK)
local theirs = ezr.slice(ezr.keysort(rnd, Y), 1, PICK)
local function mid(t) return t[math.floor(#t / 2) + 1] end
local function summary(name, rs)
  local ds = ezr.sorted(ezr.map(rs, Y))
  print(("%-8s %4d %8.3f %8.3f %6.1f %6.1f"):format(name, #rs, mid(ds),
    ezr.adds(ds).mu, ezr.adds(ezr.map(rs, ovr.at)).mu,
    ezr.adds(ezr.map(rs, age.at)).mu))
  return ds end

print(("labels spent: %d (%d method + %d random)")
      :format(oracle.spent(), #lab, #rnd))
print(("\n%-8s %4s %8s %8s %6s %6s"):format(
  "picker", "n", "med d2h", "mu d2h", ovr.name, age.name))
local dm = summary("method", mine)
local dr = summary("random", theirs)
local same = ezr.same(dm, dr)
print(("cohen d=%.2f  cliffs delta=%.2f  ks=%.2f  statistically same? %s")
      :format(ezr.cohen(dm, dr), ezr.cliffs(dm, dr), ezr.ks(dm, dr),
              tostring(same)))

print(("\n%5s %6s %6s %6s"):format("row", ovr.name, age.name, "d2h"))
local picks = {}
for _, r in ipairs(mine) do
  ezr.push(picks, idx[r])
  print(("%5d %6s %6s %6.3f"):format(idx[r], ezr.show(r[ovr.at]),
        ezr.show(r[age.at]), Y(r))) end

local yes = (not same) and mid(dm) < mid(dr)
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
      table.concat(picks, ", ") .. ']}')
