-- step5.lua: "Why are the low-rated players low-rated?"
-- Buy OVR+ for 50 random players (earlier steps are scripts that spend
-- their own labels, so ezr is reused directly). For every free column, ezr's
-- discretizer finds the cut that best separates high from low OVR+ (lowest
-- weighted sd of OVR+ on each side). The columns whose cuts explain OVR+ best
-- are the ones most to blame. Also shows an ezr Tree on OVR+, and the
-- low-rated players' averages on the blamed stats versus everyone else's.
local ezr    = require"ezr"
local oracle = require"oracle"

local t   = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local ovr = t.cols.y[1].name == "OVR+" and t.cols.y[1] or t.cols.y[2]
local age = ovr == t.cols.y[1] and t.cols.y[2] or t.cols.y[1]

-- buy the goals of 50 random players
local idx = {}
for j = 1, #t.rows do idx[j] = j end
local lab = {}
for _, j in ipairs(ezr.some(idx, 50)) do
  local r, y = t.rows[j], oracle.label(j - 1)
  r[ovr.at], r[age.at] = y["OVR+"], y["Age-"]
  lab[#lab+1] = r end
local tl = t:clone(lab)
local Y  = function(r) return r[ovr.at] end

local tree = ezr.Tree(tl, lab, Y)
tree:show(tl)
print(("\nlabels spent: %d"):format(oracle.spent()))

-- per column: how well its best cut explains OVR+ (lower = more to blame)
local scored = {}
for _, c in ipairs(tl.cols.x) do
  local best = ezr.least()
  tl:cuts(lab, c, Y, ezr.Num, best)
  local b = best()
  if b then scored[#scored+1] = {val=b[1], col=c, cut=b[3]} end end
scored = ezr.keysort(scored, function(s) return s.val end)

-- low-rated = bottom quarter of the labelled players
local srt  = ezr.keysort(lab, Y)
local nlow = math.floor(#srt / 4)
local low, rest = ezr.slice(srt, 1, nlow), ezr.slice(srt, nlow + 1)
local function mu(rows, c)
  return ezr.adds(ezr.map(rows, function(r) return r[c.at] end)).mu end

print(("\nlow-rated = bottom %d players (OVR <= %s)\n"):format(
      nlow, tostring(srt[nlow][ovr.at])))
print(("%-22s %7s %7s %9s %9s"):format("stat", "sd|cut", "cut", "low mean",
      "rest mean"))
local stats = {}
for k, s in ipairs(ezr.slice(scored, 1, 10)) do
  print(("%-22s %7.2f %7s %9.2f %9.2f"):format(s.col.name, s.val,
        tostring(s.cut), mu(low, s.col), mu(rest, s.col)))
  if k <= 3 then stats[#stats+1] = '"' .. s.col.name .. '"' end end

print('{"stats": [' .. table.concat(stats, ", ") .. ']}')
