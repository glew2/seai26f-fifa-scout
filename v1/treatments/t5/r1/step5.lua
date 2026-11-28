-- step5.lua: "Why are the low-rated players low-rated?"
-- Low-rated = the bottom quarter of OVR+. For every stat column, compare
-- low-rated players against everyone else: signed effect size (pooled-sd
-- gap), cliffs delta, and ezr's three-test `same` check. A stat is "to blame"
-- when low-rated players are clearly and significantly worse at it. The
-- biggest gaps are blamed first. Then a small tree over P(low) shows which
-- stat cuts best separate the low-rated players, and a within-age check
-- makes sure the blame is not just youth.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local floor, sqrt = math.floor, math.sqrt
local t = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(t.cols.all) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing goal columns")

local function num(v) return type(v) == "number" end

-- 1. who is low-rated? bottom 25% of OVR
local ovrs = {}
for _, r in ipairs(t.rows) do
  if num(r[ovr.at]) then ovrs[#ovrs + 1] = r[ovr.at] end end
table.sort(ovrs)
local CUT = ovrs[math.max(1, floor(0.25 * #ovrs))]
local function isLow(r) return num(r[ovr.at]) and r[ovr.at] <= CUT end

local low, rest = {}, {}
for _, r in ipairs(t.rows) do
  if num(r[ovr.at]) then
    if isLow(r) then low[#low + 1] = r else rest[#rest + 1] = r end end end

print(("players: %d   low-rated (OVR <= %d): %d   others: %d"):format(
  #t.rows, CUT, #low, #rest))
print("")

-- 2. per-stat comparison
local function vals(rows, c)
  local out = {}
  for _, r in ipairs(rows) do
    if num(r[c.at]) then out[#out + 1] = r[c.at] end end
  return ezr.sorted(out) end

local function signedCohen(xs, ys) -- (mean ys - mean xs) / pooled sd
  local x, y = ezr.adds(xs), ezr.adds(ys)
  local n, m = x.n, y.n
  local sd = sqrt(((n - 1) * x:div() ^ 2 + (m - 1) * y:div() ^ 2) / (n + m - 2))
  return (y.mu - x.mu) / (sd + 1e-32), x.mu, y.mu end

local rows = {}
for _, c in ipairs(t.cols.x) do
  local a, b = vals(low, c), vals(rest, c)
  if #a > 1 and #b > 1 then
    local d, ma, mb = signedCohen(a, b)
    local cl = ezr.cliffs(a, b)
    local real = not ezr.same(a, b)
    rows[#rows + 1] = { name = c.name, col = c, d = d, lowMu = ma,
                        restMu = mb, cliffs = cl, real = real } end end

local ranked = ezr.keysort(rows, function(s) return -s.d end)

print("Stats where low-rated players fall short (gap in pooled sd):")
print(("%-20s %8s %8s %7s %7s  %s"):format(
  "stat", "low", "others", "gap", "cliffs", "significant?"))
for k = 1, math.min(15, #ranked) do
  local s = ranked[k]
  print(("%-20s %8.1f %8.1f %7.2f %7.2f  %s"):format(
    s.name, s.lowMu, s.restMu, s.d, s.cliffs, s.real and "yes" or "no")) end

-- blame: worse in low group, significant, biggest gap first
local blame = {}
for _, s in ipairs(ranked) do
  if s.d > 0 and s.real then blame[#blame + 1] = s end end
if #blame < 3 then
  for _, s in ipairs(ranked) do
    local seen = false
    for _, b in ipairs(blame) do if b == s then seen = true end end
    if not seen and #blame < 3 then blame[#blame + 1] = s end end end

-- 3. tree: which cuts isolate the low-rated players?
print("")
print("Tree on P(low-rated) (the d2h column = fraction low-rated; lower is better):")
local Ylow = function(r) return isLow(r) and 1 or 0 end
ezr.Tree(t, t.rows, Ylow):show(t)

-- 4. is it just age? re-check the top 3 within age bands
print("")
print("Top 3 blamed stats, gap within age bands (controls for age):")
local bands = { {0, 21}, {22, 25}, {26, 29}, {30, 99} }
print(("%-20s"):format("stat") .. table.concat(ezr.map(bands, function(b)
  return ("%9s"):format(b[1] .. "-" .. b[2]) end)))
for k = 1, math.min(3, #blame) do
  local s = blame[k]
  local line = ("%-20s"):format(s.name)
  for _, b in ipairs(bands) do
    local lo, hi = {}, {}
    for _, r in ipairs(t.rows) do
      local a = r[age.at]
      if num(a) and a >= b[1] and a <= b[2] and num(r[s.col.at]) then
        if isLow(r) then lo[#lo + 1] = r[s.col.at]
        elseif num(r[ovr.at]) then hi[#hi + 1] = r[s.col.at] end end end
    if #lo >= 10 and #hi >= 10 then
      line = line .. ("%9.2f"):format((signedCohen(lo, hi)))
    else line = line .. ("%9s"):format("(few)") end end
  print(line) end

-- 5. answer
print("")
local names = {}
for k = 1, math.min(3, #blame) do names[k] = blame[k].name end
print(("Answer: low-rated players (OVR <= %d) are held back most by %s."):format(
  CUT, table.concat(names, ", ")))
for k = 1, #names do
  local s = blame[k]
  print(("  %s: low-rated avg %.1f vs others %.1f (%.2f sd lower)"):format(
    s.name, s.lowMu, s.restMu, s.d)) end
print("Note: association, not cause; ratings are built partly from these stats.")

local parts = {}
for k, n in ipairs(names) do parts[k] = '"' .. n .. '"' end
print('{"stats": [' .. table.concat(parts, ", ") .. ']}')
