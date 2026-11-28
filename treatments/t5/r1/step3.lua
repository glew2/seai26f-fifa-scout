-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Group players by their Skill moves stars (1..5). For each group, report the
-- OVR+ spread. Rank the groups with ezr's stats (cohen + cliffs + ks must all
-- agree before two groups count as "the same"). Also measure the Spearman rank
-- correlation between skill moves and OVR+. Repeat the check within age bands,
-- so the answer is not just an age effect. Say "yes" only when more skill
-- moves goes with clearly higher ratings.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local t = ezr.Tbl(ezr.csv(FILE))

local ovr, sm, age
for _, c in ipairs(t.cols.all) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Skill moves" then sm = c end
  if c.name == "Age-" then age = c end end
assert(ovr and sm and age, "missing columns")

local floor = math.floor

-- Spearman rank correlation, with tied values sharing their average rank.
local function rankOf(xs)
  local idx = {}
  for j = 1, #xs do idx[j] = j end
  table.sort(idx, function(a, b)
    if xs[a] == xs[b] then return a < b end
    return xs[a] < xs[b] end)
  local r, j = {}, 1
  while j <= #idx do
    local k = j
    while k < #idx and xs[idx[k + 1]] == xs[idx[j]] do k = k + 1 end
    local avg = (j + k) / 2
    for m = j, k do r[idx[m]] = avg end
    j = k + 1 end
  return r end

local function pearson(xs, ys)
  local n, mx, my = #xs, 0, 0
  for j = 1, n do mx = mx + xs[j]; my = my + ys[j] end
  mx, my = mx / n, my / n
  local sxy, sxx, syy = 0, 0, 0
  for j = 1, n do
    local a, b = xs[j] - mx, ys[j] - my
    sxy = sxy + a * b; sxx = sxx + a * a; syy = syy + b * b end
  return sxy / (math.sqrt(sxx * syy) + 1e-32) end

local function spearman(xs, ys) return pearson(rankOf(xs), rankOf(ys)) end

local function median(s) return s[floor(#s / 2) + 1] end
local function pct(s, p) return s[math.max(1, math.min(#s, floor(p * #s) + 1))] end

-- groups: skill moves -> list of OVR
local function groupsOf(rows)
  local g = {}
  for _, r in ipairs(rows) do
    local k = r[sm.at]
    if type(k) == "number" and type(r[ovr.at]) == "number" then
      g[k] = g[k] or {}
      g[k][#g[k] + 1] = r[ovr.at] end end
  return g end

local function sortedKeys(g)
  local ks = {}
  for k in pairs(g) do ks[#ks + 1] = k end
  table.sort(ks)
  return ks end

------------------------------------------------------------------
-- 1. Overall picture
local groups = groupsOf(t.rows)
local ks = sortedKeys(groups)

print(("players: %d   mean OVR %.1f   mean Skill moves %.2f"):format(
  #t.rows, ovr.mu, sm.mu))
print("")
print("OVR+ by number of skill moves:")
print(("%6s %5s %6s %6s %6s %6s %6s"):format(
  "stars", "n", "mean", "p10", "median", "p90", "sd"))
local named = {}
for _, k in ipairs(ks) do
  local s = ezr.sorted(groups[k])
  local n = ezr.adds(s)
  print(("%6s %5d %6.1f %6d %6d %6d %6.2f"):format(
    tostring(k), #s, n.mu, pct(s, .1), median(s), pct(s, .9), n:div()))
  named[("sm=%d"):format(k)] = groups[k] end

-- 2. Statistical ranking of the groups (higher OVR is better)
print("")
print("Statistical ranks (0 = best; ties = not significantly different):")
local rk = ezr.ranks(named, true)
local names = {}
for k in pairs(rk.ranks) do names[#names + 1] = k end
table.sort(names, function(a, b)
  if rk.ranks[a] == rk.ranks[b] then return a > b end
  return rk.ranks[a] < rk.ranks[b] end)
for _, k in ipairs(names) do
  print(("  rank %d  %s  (median OVR %d)"):format(
    rk.ranks[k], k, median(ezr.sorted(named[k])))) end

-- 3. Correlation over everyone
local xs, ys = {}, {}
for _, r in ipairs(t.rows) do
  if type(r[sm.at]) == "number" and type(r[ovr.at]) == "number" then
    xs[#xs + 1] = r[sm.at]; ys[#ys + 1] = r[ovr.at] end end
local rho = spearman(xs, ys)
print("")
print(("Spearman rho(Skill moves, OVR+) over all players: %.3f"):format(rho))

-- 4. Big groups only: lowest-stars vs highest-stars with enough players
local MINN = 20
local big = {}
for _, k in ipairs(ks) do
  if #groups[k] >= MINN then big[#big + 1] = k end end
local lowK, highK = big[1], big[#big]
local gapReal, gap = false, 0
if lowK and highK and lowK ~= highK then
  local a, b = ezr.sorted(groups[lowK]), ezr.sorted(groups[highK])
  gap = ezr.adds(b).mu - ezr.adds(a).mu
  gapReal = gap > 0 and not ezr.same(a, b)
  print(("Fewest vs most stars (groups with n>=%d): %d stars vs %d stars"):format(
    MINN, lowK, highK))
  print(("  mean gap %.2f OVR   cohen %.2f   cliffs %.2f   ks %.2f   -> %s"):format(
    gap, ezr.cohen(a, b), ezr.cliffs(a, b), ezr.ks(a, b),
    gapReal and "real difference" or "could be noise")) end

-- 5. Is it just age? Check the trend within age bands.
print("")
print("Within age bands (controls for age):")
print(("%9s %5s %7s"):format("ages", "n", "rho"))
local bands = { {0, 21}, {22, 25}, {26, 29}, {30, 99} }
local posBands, usedBands = 0, 0
for _, b in ipairs(bands) do
  local bx, by = {}, {}
  for _, r in ipairs(t.rows) do
    local a = r[age.at]
    if type(a) == "number" and a >= b[1] and a <= b[2]
       and type(r[sm.at]) == "number" then
      bx[#bx + 1] = r[sm.at]; by[#by + 1] = r[ovr.at] end end
  if #bx >= 30 then
    local br = spearman(bx, by)
    usedBands = usedBands + 1
    if br > 0.1 then posBands = posBands + 1 end
    print(("%4d-%-4d %5d %7.3f"):format(b[1], b[2], #bx, br))
  else
    print(("%4d-%-4d %5d %7s"):format(b[1], b[2], #bx, "(few)")) end end

------------------------------------------------------------------
-- Verdict: positive correlation overall, a real gap between the fewest and
-- most stars, and the trend holding in most age bands.
local yes = rho > 0.1 and gapReal and
            usedBands > 0 and posBands >= math.ceil(usedBands / 2)

print("")
if yes then
  print(("Answer: YES. More skill moves goes with higher OVR (rho %.2f, " ..
    "%d-star players avg %.1f more OVR than %d-star), and it holds within %d/%d age bands.")
    :format(rho, highK, gap, lowK, posBands, usedBands))
else
  print(("Answer: NO. The link is weak or not significant (rho %.2f, gap %.1f, " ..
    "%d/%d age bands positive).")
    :format(rho, gap, posBands, usedBands)) end
print("Note: this is association, not cause; skill moves are part of a player's card.")

print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
