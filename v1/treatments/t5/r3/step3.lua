-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Group players by their Skill moves score (1..5), then compare the
-- OVR+ ratings across groups. Three checks:
--   1. per-group n, median, mean of OVR
--   2. ezr's ranks(): groups whose OVR spreads are statistically the
--      "same" (cohen + cliffs + ks all agree) share a rank
--   3. Spearman rank correlation between Skill moves and OVR, plus a
--      head-to-head of low (1-2) vs high (4-5) skill-move players
-- Goalkeepers almost always have 1 skill move, so we also repeat the
-- head-to-head for outfield players only (GK Diving < 40).

local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"

-- load ------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(FILE) do
  if header then rows[#rows + 1] = r else header = r end end

local col = {}
for j, name in ipairs(header) do col[name] = j end
local OVR, SM, GKD = col["OVR+"], col["Skill moves"], col["GK Diving"]

-- helpers ---------------------------------------------------------
local function median(t)
  local s = ezr.sorted(t)
  return s[math.floor(#s / 2) + 1] end

local function mean(t)
  local n = 0
  for _, v in ipairs(t) do n = n + v end
  return n / math.max(1, #t) end

-- ranks with ties averaged (for Spearman)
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

local function spearman(xs, ys)
  local rx, ry = rankOf(xs), rankOf(ys)
  local mx, my = mean(rx), mean(ry)
  local sxy, sxx, syy = 0, 0, 0
  for j = 1, #rx do
    local a, b = rx[j] - mx, ry[j] - my
    sxy, sxx, syy = sxy + a * b, sxx + a * a, syy + b * b end
  return sxy / math.sqrt(sxx * syy + 1e-32) end

-- 1. per-group summary ----------------------------------------------
local groups, xs, ys = {}, {}, {}
for _, r in ipairs(rows) do
  local s, o = r[SM], r[OVR]
  if type(s) == "number" and type(o) == "number" then
    groups[s] = groups[s] or {}
    table.insert(groups[s], o)
    xs[#xs + 1], ys[#ys + 1] = s, o end end

local levels = {}
for s in pairs(groups) do levels[#levels + 1] = s end
table.sort(levels)

print(("players: %d"):format(#rows))
print("")
print(("%11s %5s %7s %7s %6s"):format(
  "skillMoves", "n", "median", "mean", "rank"))

local d = {}
for _, s in ipairs(levels) do d["sm=" .. s] = groups[s] end
local rk = ezr.ranks(d, true) -- bigger OVR is better

for _, s in ipairs(levels) do
  local g = groups[s]
  print(("%11d %5d %7.1f %7.1f %6d"):format(
    s, #g, median(g), mean(g), rk.ranks["sm=" .. s]))
end
print("(rank 0 = best OVR group; equal ranks = statistically same)")
print("")

-- 2. correlation ----------------------------------------------------
local rho = spearman(xs, ys)
print(("Spearman rho (skill moves vs OVR), all players : %.3f"):format(rho))

-- 3. head-to-head: low (1-2) vs high (4-5) ----------------------------
local function headToHead(label, keep)
  local lo, hi, sx, sy = {}, {}, {}, {}
  for _, r in ipairs(rows) do
    if keep(r) then
      local s, o = r[SM], r[OVR]
      if s <= 2 then lo[#lo + 1] = o end
      if s >= 4 then hi[#hi + 1] = o end
      sx[#sx + 1], sy[#sy + 1] = s, o end end
  local slo, shi = ezr.sorted(lo), ezr.sorted(hi)
  local same = (#lo > 1 and #hi > 1) and ezr.same(slo, shi) or true
  local cd = (#lo > 1 and #hi > 1) and ezr.cohen(slo, shi) or 0
  local cl = (#lo > 0 and #hi > 0) and ezr.cliffs(slo, shi) or 0
  print(("%s"):format(label))
  print(("  low  (1-2 moves): n=%4d median %5.1f mean %5.1f"):format(
    #lo, #lo > 0 and median(lo) or 0, mean(lo)))
  print(("  high (4-5 moves): n=%4d median %5.1f mean %5.1f"):format(
    #hi, #hi > 0 and median(hi) or 0, mean(hi)))
  print(("  cohen d %.2f   cliffs delta %.2f   statistically same? %s"):format(
    cd, cl, tostring(same)))
  print(("  spearman rho %.3f"):format(spearman(sx, sy)))
  local higher = #lo > 0 and #hi > 0 and
                 median(hi) > median(lo) and mean(hi) > mean(lo)
  return higher and not same end

print("")
local allYes = headToHead("All players:", function() return true end)
print("")
local outYes = headToHead("Outfield players only (GK Diving < 40):",
  function(r) return type(r[GKD]) == "number" and r[GKD] < 40 end)
print("")

local yes = allYes and rho > 0.1
if yes then
  print("Answer: YES. Players with more skill moves have clearly higher")
  print("ratings; the gap between 1-2 and 4-5 skill-move players is")
  print("statistically real, not noise.")
  if not outYes then
    print("(Caveat: among outfield players alone the gap is weaker.)") end
else
  print("Answer: NO. Ratings of players with many skill moves are not")
  print("reliably higher than those with few; the difference is small")
  print("or statistically indistinguishable.")
end

print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
