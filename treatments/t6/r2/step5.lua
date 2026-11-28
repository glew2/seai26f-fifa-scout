-- step5.lua: "Why are the low-rated players low-rated?"
-- Earlier steps are scripts, not modules: requiring them would rerun them and
-- spend their budget. So this reuses step2's recipe instead: label a random
-- spread of 50 players and grow ezr's tree on OVR+ alone.
-- Then ezr's own discretizer (cuts + least) finds, for each free column, the
-- cut that best separates high from low OVR+. A column is to blame when its
-- low side holds the low-rated players. Columns rank by how cleanly they split.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end

-- a random spread, so both low- and high-rated players are seen (as in step2)
local lab = ezr.some(tbl.rows, 50)
for _, r in ipairs(lab) do tbl:label(r) end

local Y    = function(r) return r[ovr] end
local tree = ezr.Tree(tbl, lab, Y)
tree:show(tbl)

-- best cut per column; keep it if the "<= v" side is the low-rated side
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local w = (function() local b = ezr.least()
               tbl:cuts(lab, c, Y, ezr.Num, b); return b() end)()
  if w then
    local yes, no = tbl:divide(lab, c, w[3])
    local muY = ezr.adds(ezr.map(yes, Y)).mu
    local muN = ezr.adds(ezr.map(no,  Y)).mu
    if muY < muN then
      ezr.push(blame, {val=w[1], name=c.name, cut=w[3],
                       ny=#yes, muY=muY, muN=muN}) end end end
blame = ezr.keysort(blame, function(b) return b.val end)

print(("\nlabels spent: %d"):format(oracle.spent()))
print("rank  column                 cut    n<=  OVR<=cut  OVR>cut  spread")
for k = 1, math.min(10, #blame) do
  local b = blame[k]
  print(("%4d  %-20s %5s %6d %9.1f %8.1f %7.2f"):format(k, b.name,
        tostring(b.cut), b.ny, b.muY, b.muN, b.val)) end
print("(low-rated players sit on the low side of these columns)")

local names = {}
for k = 1, math.min(3, #blame) do names[k] = '"' .. blame[k].name .. '"' end
print('{"stats": [' .. table.concat(names, ", ") .. ']}')
