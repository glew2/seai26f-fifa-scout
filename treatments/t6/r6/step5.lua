-- step5.lua: "Why are the low-rated players low-rated?"
-- Label 50 random outfield players, call the lowest third by OVR "low-rated",
-- and blame the free stats where they fall furthest below the others
-- (gap in standard deviations, so columns on different scales compare fairly).
-- Goalkeepers (1 skill move, as in step3) and the GK columns are left out:
-- keepers' stats mean different things and would muddy the comparison.
-- (Earlier steps are scripts with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr = tbl.cols.y[1]

local skill
for _, c in ipairs(tbl.cols.x) do
  if c.name == "Skill moves" then skill = c end end

local pool = {}
for _, row in ipairs(tbl.rows) do
  if row[skill.at] ~= 1 then ezr.push(pool, row) end end

local lab = ezr.some(pool, 50)
for _, row in ipairs(lab) do tbl:label(row) end
lab = ezr.keysort(lab, function(r) return r[ovr.at] end)

local cut = math.floor(#lab / 3)
local low, rest = ezr.slice(lab, 1, cut), ezr.slice(lab, cut + 1)

local function values(rows, col)
  local out = {}
  for _, r in ipairs(rows) do
    if r[col.at] ~= "?" then ezr.push(out, r[col.at]) end end
  return out end

local blame = {}
for _, col in ipairs(tbl.cols.x) do
  if not col.name:find"^GK " then
    local a, b = values(low, col), values(rest, col)
    local lo, hi = ezr.adds(a):mid(), ezr.adds(b):mid()
    local d = ezr.cohen(a, b)
    if lo > hi then d = -d end -- only a shortfall counts against a player
    ezr.push(blame, {name=col.name, low=lo, rest=hi, d=d}) end end
blame = ezr.keysort(blame, function(s) return -s.d end)

local function meanOvr(rows)
  return ezr.adds(ezr.map(rows, function(r) return r[ovr.at] end)):mid() end

print(("Why are the low-rated players low-rated? (%d labels spent; outfield only)")
      :format(oracle.spent()))
print(("Low-rated: bottom %d, mean OVR %.1f. Others: %d, mean OVR %.1f.\n")
      :format(#low, meanOvr(low), #rest, meanOvr(rest)))
print("Stats where the low-rated fall furthest behind:")
print(("%-20s %9s %7s %12s"):format("column", "low-rated", "others", "gap (in sd)"))
for _, s in ipairs(ezr.slice(blame, 1, 10)) do
  print(("%-20s %9.1f %7.1f %12.2f"):format(s.name, s.low, s.rest, s.d)) end

print(("\nMostly to blame: %s, then %s, then %s.")
      :format(blame[1].name, blame[2].name, blame[3].name))
print("These go with a low rating in a small sample; that does not prove they cause it.")
print(('{"stats": ["%s", "%s", "%s"]}')
      :format(blame[1].name, blame[2].name, blame[3].name))
