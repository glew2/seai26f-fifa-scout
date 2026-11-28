-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Buy OVR+ for 50 players spread evenly across the Skill-moves levels
-- (a free column), then compare ratings of low-trick (1-2) and high-trick
-- (4-5) players with ezr's stats (same = cohen+cliffs+ks, ranks).
-- (Earlier steps are scripts that spend budget when required, so we reuse
-- ezr directly in the same style rather than requiring them.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)

local rows = {}
for r in ezr.csv("../../../data/scout1000.csv") do rows[#rows+1] = r end
local tbl = ezr.Tbl(rows)
local sm
for at, s in ipairs(tbl.cols.names) do if s == "Skill moves" then sm = at end end

-- group free rows by skill-moves level, then label round-robin across levels
local groups = {}
for j = 0, #tbl.rows - 1 do
  local v = tbl.rows[j+1][sm]
  groups[v] = groups[v] or {}
  table.insert(groups[v], j) end
local levels = ezr.keys(groups)
for _, v in ipairs(levels) do groups[v] = ezr.shuffle(groups[v]) end

local ovrs, k, any = {}, 0, true
while oracle.spent() < ezr.the.budget and any do
  k, any = k + 1, false
  for _, v in ipairs(levels) do
    local j = groups[v][k]
    if j and oracle.spent() < ezr.the.budget then
      any = true
      ovrs[v] = ovrs[v] or {}
      table.insert(ovrs[v], oracle.label(j)["OVR+"]) end end end

print("Labelled players: " .. oracle.spent())
print(("%12s %4s %7s %6s"):format("Skill moves", "n", "meanOVR", "sd"))
local named, low, high = {}, {}, {}
for _, v in ipairs(levels) do
  if ovrs[v] then
    local num = ezr.adds(ovrs[v])
    print(("%12s %4d %7.1f %6.1f"):format(tostring(v), num.n, num.mu, num:div()))
    named["sm=" .. v] = ovrs[v]
    for _, y in ipairs(ovrs[v]) do
      if v <= 2 then low[#low+1] = y elseif v >= 4 then high[#high+1] = y end end end end

local rk = ezr.ranks(named, true)
print("\nRanks by median OVR+ (0 = best; ties share a rank):")
for _, n in ipairs(ezr.keys(rk.ranks)) do print(("  %-6s rank %d"):format(n, rk.ranks[n])) end

local lo, hi = ezr.adds(low), ezr.adds(high)
local ls, hs = ezr.sorted(low), ezr.sorted(high)
local same = ezr.same(ls, hs)
print(("\nLow tricks (1-2): n=%d mean OVR %.1f"):format(lo.n, lo.mu))
print(("High tricks (4-5): n=%d mean OVR %.1f"):format(hi.n, hi.mu))
print(("cohen %.2f  cliffs %.2f  ks %.2f  -> %s"):format(
  ezr.cohen(ls, hs), ezr.cliffs(ls, hs), ezr.ks(ls, hs),
  same and "statistically the same" or "statistically different"))

local yes = lo.n > 0 and hi.n > 0 and hi.mu > lo.mu and not same
print(yes and "Answer: yes, more skill moves go with higher ratings."
          or  "Answer: no clear evidence that more skill moves mean higher ratings.")
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
