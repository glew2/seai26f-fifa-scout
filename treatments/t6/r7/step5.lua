-- step5.lua: "Why are the low-rated players low-rated?"
-- Compare low-rated players with the rest, stat by stat: the stats where the
-- low group falls furthest behind (in spread units) take most of the blame.
-- Earlier steps export no functions (requiring them would rerun them and spend
-- labels), so this reuses step3's setup, keeper rule and ezr's statistics.
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))

local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end

-- 1. goalkeepers are rated on different stats, so set them aside
local outfield, id = {}, {}
for n, row in ipairs(tbl.rows) do
  id[row] = n - 1
  if row[at["PAC"]] ~= row[at["GK Diving"]] then ezr.push(outfield, row) end end

-- 2. buy 50 random outfield ratings; "low-rated" = the bottom third of them
local lab, ovr = ezr.some(outfield, 50), {}
for _, row in ipairs(lab) do ovr[row] = oracle.label(id[row])["OVR+"] end
lab = ezr.keysort(lab, function(r) return ovr[r] end)
local cut = ovr[lab[math.floor(#lab / 3)]]

local low, rest = {}, {}
for _, row in ipairs(lab) do
  ezr.push(ovr[row] <= cut and low or rest, row) end

-- 3. for each stat, how far behind is the low group?
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  if not c.name:find"^GK " then
    local a = ezr.map(low,  c.at)
    local b = ezr.map(rest, c.at)
    local lo, hi = ezr.adds(a).mu, ezr.adds(b).mu
    if lo < hi then
      ezr.push(blame, {name = c.name, low = lo, rest = hi,
                       d = ezr.cohen(a, b)}) end end end
blame = ezr.keysort(blame, function(s) return -s.d end)

-- 4. report
print(("Labels bought: %d outfield players (goalkeepers set aside).")
      :format(oracle.spent()))
print(("Low-rated means OVR %d or less: %d players, against %d rated higher.\n")
      :format(cut, #low, #rest))
print("Where low-rated players fall furthest behind:")
print("stat                  low mean  others   gap (in spreads)")
for i = 1, math.min(8, #blame) do
  local s = blame[i]
  print(("%-20s  %8.1f  %6.1f   %.2f"):format(s.name, s.low, s.rest, s.d)) end

print(("\nMost to blame: %s, then %s, then %s.")
      :format(blame[1].name, blame[2].name, blame[3].name))
print("These stats go with a low rating in a small sample; that is not proof they cause it.")

print(('{"stats": ["%s", "%s", "%s"]}')
      :format(blame[1].name, blame[2].name, blame[3].name))
