-- step5.lua: "Why are the low-rated players low-rated?"
--
-- Method:
--   1. Split the 1,000 players into "low-rated" (bottom 25% of OVR+)
--      and "the rest".
--   2. For every stat (the x columns: everything except the goals
--      OVR+ and Age-), measure how far the low-rated group falls
--      behind the rest:
--        * cohen's d (gap in pooled standard deviations),
--        * cliffs delta (how often a low player is beaten by a
--          rest player),
--        * ezr's same() test (cohen + cliffs + ks must all agree).
--      Stats where the low group is clearly WORSE are to blame; the
--      bigger the gap, the more blame.
--   3. As a cross-check, grow an ezr regression tree on OVR+ and
--      print the path of rules that leads to the lowest-rated leaf.

local ezr = require"ezr"

local FILE  = "../../../data/fifa1000.csv"
local LOWQ  = 0.25   -- bottom quarter of OVR counts as "low-rated"

-- load -------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(FILE) do
  if header then rows[#rows + 1] = r else header = r end end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end end

-- split into low-rated vs the rest -----------------------------------
local ovrs = {}
for _, r in ipairs(tbl.rows) do
  if type(r[ovr.at]) == "number" then ovrs[#ovrs + 1] = r[ovr.at] end end
table.sort(ovrs)
local cut = ovrs[math.max(1, math.floor(LOWQ * #ovrs))]

local low, rest = {}, {}
for _, r in ipairs(tbl.rows) do
  local o = r[ovr.at]
  if type(o) == "number" then
    if o <= cut then low[#low + 1] = r else rest[#rest + 1] = r end end end

local function mean(t)
  local n = 0
  for _, v in ipairs(t) do n = n + v end
  return n / math.max(1, #t) end

local function lowMean(rs)
  local t = {}
  for _, r in ipairs(rs) do t[#t + 1] = r[ovr.at] end
  return mean(t) end

print(("players: %d   OVR mean %.1f sd %.1f"):format(
  #tbl.rows, ovr:mid(), ovr:div()))
print(("low-rated = OVR <= %d (bottom %d%%): n=%d, mean OVR %.1f"):format(
  cut, math.floor(LOWQ * 100 + 0.5), #low, lowMean(low)))
print(("the rest  = OVR >  %d           : n=%d, mean OVR %.1f"):format(
  cut, #rest, lowMean(rest)))
print("")

-- per-stat gap --------------------------------------------------------
local function values(rs, at)
  local t = {}
  for _, r in ipairs(rs) do
    if type(r[at]) == "number" then t[#t + 1] = r[at] end end
  return ezr.sorted(t) end

local report = {}
for _, c in ipairs(tbl.cols.x) do
  local a, b = values(low, c.at), values(rest, c.at)
  if #a > 1 and #b > 1 then
    local ma, mb = mean(a), mean(b)
    local d  = ezr.cohen(a, b)
    local signed = (mb >= ma) and d or -d   -- + means low group is worse
    report[#report + 1] = {
      name = c.name, low = ma, rest = mb, d = signed,
      cliffs = ezr.cliffs(a, b), same = ezr.same(a, b) } end end

table.sort(report, function(x, y)
  if x.d == y.d then return x.name < y.name end
  return x.d > y.d end)

print(("%-20s %8s %8s %8s %7s  %s"):format(
  "stat", "low", "rest", "cohen d", "cliffs", "verdict"))
for j, s in ipairs(report) do
  if j <= 12 then
    local verdict = s.same and "no real gap"
                    or (s.d > 0 and "LOW GROUP WORSE" or "low group better")
    print(("%-20s %8.1f %8.1f %8.2f %7.2f  %s"):format(
      s.name, s.low, s.rest, s.d, s.cliffs, verdict)) end end
print(("  ... %d stats in all (sorted by gap, biggest first)"):format(#report))
print("")

-- blame: biggest real gaps where low-rated players are worse
local blame = {}
for _, s in ipairs(report) do
  if #blame < 3 and s.d > 0 and not s.same then blame[#blame + 1] = s.name end end
for _, s in ipairs(report) do   -- fallback, should never be needed
  if #blame >= 3 then break end
  local seen = false
  for _, b in ipairs(blame) do if b == s.name then seen = true end end
  if not seen then blame[#blame + 1] = s.name end end

-- cross-check: regression tree on OVR ---------------------------------
ezr.srand(ezr.the.seed)
local Y = function(r) return type(r[ovr.at]) == "number" and r[ovr.at] or ovr:mid() end
local tree = ezr.Tree(tbl, tbl.rows, Y, ezr.Num)

local best, bestPath = nil, nil
local function walk(t, path)
  if t.at == nil then
    if best == nil or t.mu < best.mu then best, bestPath = t, path end
    return end
  local c = tbl.cols.all[t.at]
  local yesTxt = c.name .. " <= " .. ezr.show(t.v)
  local noTxt  = c.name .. " > "  .. ezr.show(t.v)
  local p1, p2 = {}, {}
  for _, s in ipairs(path) do p1[#p1 + 1] = s; p2[#p2 + 1] = s end
  p1[#p1 + 1] = yesTxt; p2[#p2 + 1] = noTxt
  walk(t.yes, p1); walk(t.no, p2) end
walk(tree, {})

print("Cross-check: a regression tree on OVR+ says the lowest-rated")
print(("leaf (n=%d, mean OVR %.1f) is reached by:"):format(
  #best.here.rows, best.mu))
for _, s in ipairs(bestPath) do print("   " .. s) end
print("")

print("Answer: low-rated players are low-rated mainly because they fall")
print("furthest behind the rest on these stats (worst first):")
for j, b in ipairs(blame) do print(("  %d. %s"):format(j, b)) end

local q = {}
for _, b in ipairs(blame) do q[#q + 1] = '"' .. b .. '"' end
print('{"stats": [' .. table.concat(q, ", ") .. ']}')
