-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Group OVR+ by Skill moves, rank the groups with ezr's stats
-- (cohen + cliffs + ks must all agree before two groups tie),
-- then check that more skill moves never means a worse rank.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local ovr = tbl.cols.y[1]
local sm
for _, c in ipairs(tbl.cols.all) do
  if c.name == "Skill moves" then sm = c end end

-- skill moves level -> list of OVR+
local d, levels = {}, {}
for _, r in ipairs(tbl.rows) do
  local k = r[sm.at]
  if k ~= "?" and r[ovr.at] ~= "?" then
    if not d[k] then d[k] = {}; levels[#levels+1] = k end
    ezr.push(d[k], r[ovr.at]) end end
levels = ezr.sorted(levels)

-- ranks wants string keys; big=true so higher OVR+ ranks first
local named = {}
for _, k in ipairs(levels) do named[tostring(k)] = d[k] end
local rk = ezr.ranks(named, true).ranks

print(("%6s %5s %7s %7s %5s"):format("skill", "n", "median", "mean", "rank"))
for _, k in ipairs(levels) do
  local s = ezr.sorted(d[k])
  print(("%6s %5d %7s %7s %5d"):format(ezr.show(k), #s,
        ezr.show(s[math.floor(#s/2)+1]), ezr.show(ezr.adds(s).mu),
        rk[tostring(k)])) end

-- yes: ranks never get worse as skill moves rise, and the
-- most-skilled group really beats the least-skilled group
local ok = true
for j = 2, #levels do
  if rk[tostring(levels[j])] > rk[tostring(levels[j-1])] then ok = false end end
local lo, hi = rk[tostring(levels[1])], rk[tostring(levels[#levels])]
ok = ok and hi < lo
print(("monotone=%s  rank(fewest)=%d  rank(most)=%d"):format(tostring(ok), lo, hi))

print('{"verdict": "' .. (ok and "yes" or "no") .. '"}')
