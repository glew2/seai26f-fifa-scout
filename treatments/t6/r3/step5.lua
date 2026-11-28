-- step5.lua: "Why are the low-rated players low-rated?"
-- For each stat, ezr's discretizer finds the one cut that best
-- separates low OVR+ players from high ones (smallest weighted sd
-- of OVR+ on the two sides). The stats whose cuts explain OVR+
-- best are the most to blame. Each is reported with its cut and
-- the mean OVR+ on each side.
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c.at end end
local Y = function(r) return r[ovr] end

-- best single cut per stat, scored by leftover OVR+ spread
local found = {}
for _, c in ipairs(tbl.cols.x) do
  local best = ezr.least()
  tbl:cuts(tbl.rows, c, Y, ezr.Num, best)
  local b = best()
  if b then found[#found + 1] = {score = b[1], col = c, cut = b[3]} end end
found = ezr.keysort(found, function(f) return f.score end)

print(("%-22s %8s %6s %9s %9s"):format(
  "stat", "cut", "sd", "OVR<=cut", "OVR>cut"))
local names = {}
for k, f in ipairs(ezr.slice(found, 1, 10)) do
  local lo, hi = tbl:divide(tbl.rows, f.col, f.cut)
  print(("%-22s %8s %6.2f %9.2f %9.2f"):format(
    f.col.name, ezr.show(f.cut), f.score,
    ezr.adds(ezr.map(lo, Y)).mu, ezr.adds(ezr.map(hi, Y)).mu))
  if k <= 3 then names[#names + 1] = '"' .. f.col.name .. '"' end end
print(("overall OVR+ sd %.2f (lower sd after a cut = more blame)"):format(
  tbl.cols.all[ovr]:div()))

print('{"stats": [' .. table.concat(names, ", ") .. ']}')
