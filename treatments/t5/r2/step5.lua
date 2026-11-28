-- step5.lua: "Why are the low-rated players low-rated?"
-- Split the 1,000 players into "low-rated" (bottom 25% on OVR+) and
-- "the rest". For every x column (stats only, not the goals OVR+/Age-):
--   (1) blame = how far below the rest the low group sits, in pooled
--       standard deviations (signed Cohen's d: rest mean - low mean);
--   (2) check with ezr.same (cohen + cliffs + ks) that the gap is real.
-- Columns where the low group is NOT worse get no blame. The 3 columns
-- with the biggest real gap are most to blame.
-- As a cross-check, grow a small ezr regression Tree on OVR+ and show
-- which stats it splits on to reach the lowest-rated leaves.
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
local LOWQ = 0.25          -- bottom quarter = "low-rated"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end end
assert(ovr, "no OVR+ column")

-- threshold for low-rated
local ovrs = ezr.sorted(ezr.map(tbl.rows, function(r) return r[ovr.at] end))
local cut  = ovrs[math.max(1, math.floor(#ovrs * LOWQ))]

local low, rest = {}, {}
for _, r in ipairs(tbl.rows) do
  if r[ovr.at] ~= "?" then
    if r[ovr.at] <= cut then ezr.push(low, r) else ezr.push(rest, r) end end end

print(("players: %d   OVR mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div()))
print(("low-rated = OVR+ <= %s  (%d players)   rest: %d players"):format(
  ezr.show(cut), #low, #rest))
print("")

-- blame each x column
local function values(rows, c)
  local t = {}
  for _, r in ipairs(rows) do
    if r[c.at] ~= "?" then t[#t + 1] = r[c.at] end end
  return t end

local scores = {}
for _, c in ipairs(tbl.cols.x) do
  if c.mu then  -- numeric columns only
    local a, b = values(low, c), values(rest, c)
    local na, nb = ezr.adds(a), ezr.adds(b)
    local n, m = na.n, nb.n
    local sd = math.sqrt(((n-1)*na:div()^2 + (m-1)*nb:div()^2) / (n+m-2))
    local d = (nb.mu - na.mu) / (sd + 1e-32)
    local real = not ezr.same(ezr.sorted(a), ezr.sorted(b))
    local blame = (real and d > 0) and d or 0
    scores[#scores + 1] = {name=c.name, low=na.mu, rest=nb.mu,
                           d=d, real=real, blame=blame} end end

local ranked = ezr.keysort(scores, function(s) return -s.blame end)

print(("%-20s %8s %8s %7s %6s"):format("stat", "low mu", "rest mu", "gap(d)", "real"))
for k = 1, math.min(12, #ranked) do
  local s = ranked[k]
  print(("%-20s %8.1f %8.1f %7.2f %6s"):format(
    s.name, s.low, s.rest, s.d, tostring(s.real))) end
print("(gap(d) = rest mean minus low mean, in pooled sd units;")
print(" real = cohen+cliffs+ks say the two groups differ)")

-- cross-check: a small regression tree on OVR+
print("")
print("Regression tree on OVR+ (lower mu = lower rating, listed first):")
ezr.the.maxd = 3
local Yovr = function(r) return r[ovr.at] end
local tree = ezr.Tree(tbl, tbl.rows, Yovr, ezr.Num)
tree:show(tbl)

local top = {}
for k = 1, 3 do top[k] = '"' .. ranked[k].name .. '"' end

print("")
print(("Answer: low-rated players fall furthest behind on %s, %s and %s."):format(
  ranked[1].name, ranked[2].name, ranked[3].name))

print('{"stats": [' .. table.concat(top, ", ") .. ']}')
