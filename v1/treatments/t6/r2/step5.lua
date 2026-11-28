-- step5.lua: "Why are the low-rated players low-rated?"
-- Split players into low-rated (bottom 25% by OVR+) and the rest,
-- then, for each stat (the x columns), measure the gap with
-- ezr's cohen (mean gap in pooled-sd units). The stats where
-- low-rated players fall furthest below the rest are most to blame.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local LOW = 0.25                         -- "low-rated" = bottom quarter

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end end

local rows = ezr.keysort(tbl.rows, function(r) return r[ovr.at] end)
local n    = math.floor(LOW * #rows)
local low, rest = ezr.slice(rows, 1, n), ezr.slice(rows, n + 1)
print(("Low-rated: %d players (OVR <= %s)   rest: %d players"):format(
  #low, ezr.show(low[#low][ovr.at]), #rest))

-- blame = how far below the rest the low group sits, in sd units
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  local xs = ezr.sorted(ezr.map(low,  c.at))
  local ys = ezr.sorted(ezr.map(rest, c.at))
  local lo, hi = ezr.adds(xs), ezr.adds(ys)
  if lo:mid() < hi:mid() then
    ezr.push(blame, {name=c.name, d=ezr.cohen(xs, ys),
                     lo=lo:mid(), hi=hi:mid(),
                     same=ezr.same(xs, ys)}) end end
blame = ezr.keysort(blame, function(b) return -b.d end)

print(("%4s %-20s %7s %7s %6s %s"):format(
  "rank", "stat", "lowMean", "restMu", "cohen", "real gap?"))
for k, b in ipairs(blame) do
  if k <= 10 then
    print(("%4d %-20s %7.1f %7.1f %6.2f %s"):format(
      k, b.name, b.lo, b.hi, b.d, tostring(not b.same))) end end

local top = {}
for k = 1, math.min(3, #blame) do top[k] = '"' .. blame[k].name .. '"' end
print('{"stats": [' .. table.concat(top, ", ") .. ']}')
