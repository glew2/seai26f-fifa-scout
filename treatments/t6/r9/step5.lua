-- step5.lua: "Why are the low-rated players low-rated?"
-- Buy OVR+ for 50 random players (as in step2). For every free column,
-- use ezr's discretizer (TBL:cuts with a `least` reducer, as inside
-- ezr's Tree) to find the cut that best separates low from high OVR+.
-- A column is to blame if players at or below its cut have a lower
-- mean OVR+ than players above it. Blamed columns are ranked by how
-- well their cut purifies OVR+ (lower weighted sd = more to blame).
-- Total spend: 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, BUDGET = "../../../data/scout1000.csv", 50

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
local ovr = tbl.cols.y[1]

-- 1. buy OVR+ for a random sample of the pool (as in step2)
ezr.srand(ezr.the.seed)
local lab = {}
for _, r in ipairs(ezr.some(rows, BUDGET)) do
  r[ovr.at] = ovr:add(oracle.label(idx[r])["OVR+"])
  ezr.push(lab, r) end
local Y = function(r) return r[ovr.at] end

-- 2. best cut per column (ezr's discretizer), kept if low side = low OVR+
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local b = (function(best) tbl:cuts(lab, c, Y, ezr.Num, best); return best() end)(ezr.least())
  if b then
    local yes, no = tbl:divide(lab, c, b[3])
    local lo, hi = ezr.adds(ezr.map(yes, Y)), ezr.adds(ezr.map(no, Y))
    if lo.mu < hi.mu then
      ezr.push(blame, {val=b[1], name=c.name, v=b[3], lo=lo.mu, hi=hi.mu,
                       n=#yes}) end end end
blame = ezr.keysort(blame, function(x) return x.val end)

-- 3. report
print(("labels spent: %d   mean OVR+ of sample: %.1f"):format(oracle.spent(), ovr.mu))
print(("\n%-20s %6s %5s %9s %9s %7s"):format(
  "column", "cut<=", "n", "OVR+ low", "OVR+ high", "sd"))
for j = 1, math.min(10, #blame) do
  local x = blame[j]
  print(("%-20s %6s %5d %9.1f %9.1f %7.2f"):format(
    x.name, ezr.show(x.v), x.n, x.lo, x.hi, x.val)) end

local top = {}
for j = 1, math.min(3, #blame) do top[j] = '"' .. blame[j].name .. '"' end
print('{"stats": [' .. table.concat(top, ", ") .. ']}')
