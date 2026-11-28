-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
-- The best trade-offs are the Pareto front over the two goals:
-- OVR+ (higher is better) and Age- (younger is better). A player is on
-- the front if no other player is at least as good on both goals and
-- strictly better on one. Players tied on both goals with a front
-- player are also on the front, since neither dominates the other.
-- For context, each front player also gets ezr's disty (distance to
-- heaven) and wins score.
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing OVR+ or Age- column")

-- original row numbers (0-based data rows)
local index = {}
for j, r in ipairs(tbl.rows) do index[r] = j - 1 end

-- keep only rows with both goals known
local rows = {}
for _, r in ipairs(tbl.rows) do
  if r[ovr.at] ~= "?" and r[age.at] ~= "?" then rows[#rows + 1] = r end end

-- does a dominate b? (a no worse on both goals, strictly better on one)
local function dominates(a, b)
  local ao, aa, bo, ba = a[ovr.at], a[age.at], b[ovr.at], b[age.at]
  return ao >= bo and aa <= ba and (ao > bo or aa < ba) end

-- Sweep: sort by age ascending, then OVR descending. A row is on the
-- front if its OVR is at least the best OVR among all strictly younger
-- players, and it is the best OVR at its own age.
local sortedRows = ezr.keysort(rows, function(r)
  return r[age.at] * 1e4 - r[ovr.at] end)

local front = {}
local bestYounger = -math.huge   -- best OVR among strictly younger ages
local j = 1
while j <= #sortedRows do
  local a = sortedRows[j][age.at]
  local k = j
  while k < #sortedRows and sortedRows[k + 1][age.at] == a do k = k + 1 end
  local top = sortedRows[j][ovr.at]  -- best OVR at this age
  if top > bestYounger then
    for m = j, k do
      if sortedRows[m][ovr.at] == top then front[#front + 1] = sortedRows[m] end end end
  bestYounger = math.max(bestYounger, top)
  j = k + 1 end

-- sanity check by brute force
for _, f in ipairs(front) do
  for _, r in ipairs(rows) do
    assert(not dominates(r, f), "front row is dominated") end end

local Y   = tbl:Y()
local win = tbl:wins()

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div(), age.mu, age:div()))
print(("best trade-offs (Pareto front over OVR+ high, Age- low): %d players"):format(
  #front))
print("")
print(("%6s %5s %5s %7s %6s"):format("row", "Age", "OVR", "d2h", "wins"))
for _, r in ipairs(front) do
  print(("%6d %5s %5s %7.3f %6.1f"):format(
    index[r], ezr.show(r[age.at]), ezr.show(r[ovr.at]), Y(r), win(r))) end
print("")
print("Read down the list: each older player is only there because he is")
print("rated higher than every younger player. No one off this list is both")
print("younger-or-same-age and higher-or-same-rated than someone on it.")
print("Note: d2h = distance to heaven (0 best); wins = % of gap from median")
print("      player to best player closed.")

local ids = {}
for _, r in ipairs(front) do ids[#ids + 1] = index[r] end
table.sort(ids)
print('{"front": [' .. table.concat(ids, ", ") .. ']}')
