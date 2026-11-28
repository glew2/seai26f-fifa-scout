-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- step1/step2 are scripts, not modules: requiring them would rerun them and
-- spend their budget. So this reuses ezr's pieces they call (Tbl, label,
-- shuffle, ranks, same) instead.
-- Plan: group players by the free "Skill moves" column, label 50 of them spread
-- evenly across the groups, then use ezr's stats to compare OVR+ across groups.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local sm, ovr
for _, c in ipairs(tbl.cols.all) do
  if c.name == "Skill moves" then sm = c.at end
  if c.name == "OVR+" then ovr = c.at end end

-- group by skill moves (free to read), shuffled within each group
local groups = {}
for _, r in ipairs(tbl.rows) do
  local k = r[sm]
  groups[k] = groups[k] or {}
  ezr.push(groups[k], r) end
local ks = ezr.keys(groups)
for _, k in ipairs(ks) do groups[k] = ezr.shuffle(groups[k]) end

-- round-robin across groups, so rare groups still get labels (stratified)
local got, n, more = {}, 0, true
while n < 50 and more do
  more = false
  for _, k in ipairs(ks) do
    local g = groups[k]
    if #g > 0 and n < 50 then
      got[k] = got[k] or {}
      ezr.push(got[k], tbl:label(table.remove(g)))
      n, more = n + 1, true end end end

-- OVR+ per group, ranked by ezr's stats (rank 0 = best)
local d, lo, hi = {}, {}, {}
for _, k in ipairs(ks) do
  if got[k] then
    d["skill" .. k] = ezr.map(got[k], function(r) return r[ovr] end)
    for _, r in ipairs(got[k]) do
      ezr.push(k <= 2 and lo or hi, r[ovr]) end end end
local rk = ezr.ranks(d, true)

print("group     n  median   mean  rank")
for _, k in ipairs(ezr.keys(d)) do
  local s = ezr.sorted(d[k])
  print(("%-7s %3d %7s %6s %5d"):format(k, #s,
        tostring(s[math.floor(#s/2)+1]),
        tostring(ezr.round(ezr.adds(s).mu, 1)), rk.ranks[k])) end

-- low (1-2 skill moves) vs high (3-5 skill moves)
local L, H = ezr.sorted(lo), ezr.sorted(hi)
local muL, muH = ezr.adds(L).mu, ezr.adds(H).mu
local same = (#L > 1 and #H > 1) and ezr.same(L, H)
print(("\nlow skill (1-2): n=%d mean OVR %s"):format(#L, tostring(ezr.round(muL, 1))))
print(("high skill (3-5): n=%d mean OVR %s"):format(#H, tostring(ezr.round(muH, 1))))
print(("cohen %s  cliffs %s  statistically same? %s"):format(
  tostring(ezr.round(ezr.cohen(L, H))), tostring(ezr.round(ezr.cliffs(L, H))),
  tostring(same)))
print("(note: skill moves is linked to position; e.g. keepers mostly have 1)")
print(("labels spent: %d"):format(oracle.spent()))

local verdict = (muH > muL and not same) and "yes" or "no"
print('{"verdict": "' .. verdict .. '"}')
