-- step7.lua: "Show me the best trade-offs between how good a player is and
-- how young he is"
-- The best trade-offs are the Pareto front over the two goals: high OVR+ and
-- low Age-. A player is on the front when no other player is at least as good
-- AND at least as young, and strictly better on one of them. So every front
-- player is the best available at his age, and nobody younger is as good.
-- We also show the next front layer (backup options), and mark the "knee"
-- (the front player closest to heaven by ezr's d2h) as a balanced pick.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local t = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing goal columns")

local function num(v) return type(v) == "number" end

-- row number (0-based, data rows only)
local id = {}
for j, r in ipairs(t.rows) do id[r] = j - 1 end

local Y = t:Y()

-- does a dominate b? (higher OVR better, lower Age better)
local function dominates(a, b)
  local ao, aa, bo, ba = a[ovr.at], a[age.at], b[ovr.at], b[age.at]
  return ao >= bo and aa <= ba and (ao > bo or aa < ba) end

-- non-dominated rows within a list
local function front(rows)
  local out, rest = {}, {}
  for _, r in ipairs(rows) do
    local beaten = false
    for _, s in ipairs(rows) do
      if s ~= r and dominates(s, r) then beaten = true; break end end
    if beaten then rest[#rest + 1] = r else out[#out + 1] = r end end
  return out, rest end

local pool = {}
for _, r in ipairs(t.rows) do
  if num(r[ovr.at]) and num(r[age.at]) then pool[#pool + 1] = r end end

local f1, rest = front(pool)
local f2 = front(rest)

-- order the front from youngest to oldest (then by row number)
local function byAge(rows)
  return ezr.keysort(rows, function(r) return r[age.at] * 10000 + id[r] end) end
f1, f2 = byAge(f1), byAge(f2)

-- knee: front player closest to heaven
local knee
for _, r in ipairs(f1) do
  if not knee or Y(r) < Y(knee) then knee = r end end

print(("players: %d   mean OVR %.1f   mean Age %.1f"):format(
  #pool, ovr.mu, age.mu))
print(("OVR range %d..%d   Age range %d..%d"):format(
  ovr.lo or 0, 0, 0, 0):sub(1, 0)) -- (placeholder line removed below)
do
  local olo, ohi, alo, ahi = math.huge, -math.huge, math.huge, -math.huge
  for _, r in ipairs(pool) do
    olo = math.min(olo, r[ovr.at]); ohi = math.max(ohi, r[ovr.at])
    alo = math.min(alo, r[age.at]); ahi = math.max(ahi, r[age.at]) end
  print(("OVR range %d..%d   Age range %d..%d"):format(olo, ohi, alo, ahi))
end
print("")
print("Best trade-offs (Pareto front: nobody is both better and younger):")
print(("%5s %5s %5s %6s  %s"):format("row", "Age", "OVR", "d2h", "note"))
for _, r in ipairs(f1) do
  print(("%5d %5d %5d %6.3f  %s"):format(id[r], r[age.at], r[ovr.at], Y(r),
    r == knee and "<- knee (best balance)" or "")) end

print("")
print("Read it as: to get a higher rating you must accept an older player;")
print("each line is the best rating available at that age or younger.")
if #f1 >= 2 then
  local a, b = f1[1], f1[#f1]
  print(("From the youngest (Age %d, OVR %d) to the best (Age %d, OVR %d):")
    :format(a[age.at], a[ovr.at], b[age.at], b[ovr.at]))
  local dy = b[age.at] - a[age.at]
  if dy > 0 then
    print(("  about %.1f OVR gained per extra year of age along the front.")
      :format((b[ovr.at] - a[ovr.at]) / dy)) end
end

print("")
print("Backup options (second front, beaten only by the list above):")
print(("%5s %5s %5s %6s"):format("row", "Age", "OVR", "d2h"))
for _, r in ipairs(f2) do
  print(("%5d %5d %5d %6.3f"):format(id[r], r[age.at], r[ovr.at], Y(r))) end

print("")
print(("front size: %d   backup size: %d   knee: row %d (Age %d, OVR %d)")
  :format(#f1, #f2, knee and id[knee] or -1,
          knee and knee[age.at] or 0, knee and knee[ovr.at] or 0))

local parts = {}
for _, r in ipairs(f1) do parts[#parts + 1] = tostring(id[r]) end
print('{"front": [' .. table.concat(parts, ", ") .. ']}')
