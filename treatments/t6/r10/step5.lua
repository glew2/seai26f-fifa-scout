-- step5.lua: "Why are the low-rated players low-rated?"
-- Label a random spread of players (as in step2), then ask ezr's
-- discretizer, column by column, for the single cut that best separates
-- low OVR+ from high OVR+ (least weighted sd of OVR+ on the two sides).
-- Columns whose best cut purifies OVR+ the most are the most to blame:
-- players on the low side of that cut are the low-rated ones.
-- An ezr regression tree on OVR+ is printed as a second view.
local ezr    = require"ezr"
local oracle = require"oracle"

local BUDGET, TOP = 50, 3

local t = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
t.model = oracle.model

local ovr
for _, c in ipairs(t.cols.y) do if c.name == "OVR+" then ovr = c.at end end

-- 1. label: a random spread of players (as in step2)
local lab = ezr.some(t.rows, BUDGET)
for _, r in ipairs(lab) do t:disty(r) end      -- buys the goals of each row
local Y = function(r) return r[ovr] end

-- 2. blame: each column's best OVR+ cut, scored by ezr's cut value
local blame = {}
for _, c in ipairs(t.cols.x) do
  local best = ezr.least()
  t:cuts(lab, c, Y, ezr.Num, best)
  local b = best()
  if b then
    local yes, no = t:divide(lab, c, b[3])
    local lo, hi = ezr.adds(ezr.map(yes, Y)), ezr.adds(ezr.map(no, Y))
    ezr.push(blame, {val=b[1], name=c.name, cut=b[3], lo=lo, hi=hi})
  end
end
blame = ezr.keysort(blame, function(b) return b.val end)

-- 3. report
print(("labels spent: %d"):format(oracle.spent()))
print(("%-22s %7s %8s %12s %12s"):format(
  "column", "sd-left", "cut", "OVR if <=", "OVR if >"))
for k, b in ipairs(blame) do
  if k > 10 then break end
  print(("%-22s %7.2f %8s %7.1f (%2d) %7.1f (%2d)"):format(
    b.name, b.val, ezr.show(b.cut), b.lo.mu, b.lo.n, b.hi.mu, b.hi.n))
end

print("\nregression tree on OVR+ (labelled players):")
ezr.Tree(t, lab, Y):show(t)

local out = {}
for k = 1, math.min(TOP, #blame) do
  out[k] = '"' .. blame[k].name .. '"'
end
print('{"stats": [' .. table.concat(out, ", ") .. ']}')
