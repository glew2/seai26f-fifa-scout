-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Group the 1,000 players by their Skill moves (1..5 stars). For each
-- group, summarize OVR+ (n, median, mean, sd). Then:
--   (1) rank the groups with ezr.ranks: groups whose OVR+ samples are
--       statistically the "same" (cohen + cliffs + ks all agree) share
--       a rank, best (highest OVR+) first;
--   (2) measure the overall monotone trend with Spearman's rho between
--       Skill moves and OVR+ over all players.
-- Verdict "yes" if the trend is positive (rho >= 0.1), and the
-- top-skill group beats the bottom-skill group on median OVR+, and the
-- two are NOT statistically the same.
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))

-- find columns by name
local ovr, sm
for _, c in ipairs(tbl.cols.all) do
  if c.name == "OVR+"        then ovr = c end
  if c.name == "Skill moves" then sm  = c end end
assert(ovr and sm, "missing OVR+ or Skill moves column")

local function median(t)
  local s = ezr.sorted(t)
  local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n + 1) / 2] end
  return (s[n / 2] + s[n / 2 + 1]) / 2 end

-- group OVR+ values by skill moves
local groups, levels = {}, {}
local xs, ys = {}, {}
for _, r in ipairs(tbl.rows) do
  local k, v = r[sm.at], r[ovr.at]
  if k ~= "?" and v ~= "?" then
    if not groups[k] then groups[k] = {}; levels[#levels + 1] = k end
    ezr.push(groups[k], v)
    ezr.push(xs, k); ezr.push(ys, v) end end
table.sort(levels)

-- statistical ranking of groups (higher OVR+ is better)
local d = {}
for _, k in ipairs(levels) do d["sm" .. k] = groups[k] end
local rk = ezr.ranks(d, true)

print(("players: %d   OVR mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div()))
print("")
print(("%11s %5s %7s %7s %6s %5s"):format(
  "skill moves", "n", "median", "mean", "sd", "rank"))
for _, k in ipairs(levels) do
  local g = ezr.adds(groups[k])
  print(("%11s %5d %7.1f %7.1f %6.1f %5d"):format(
    ezr.show(k), g.n, median(groups[k]), g.mu, g:div(),
    rk.ranks["sm" .. k])) end
print("(rank 0 = best; groups sharing a rank are statistically the same)")

-- Spearman rank correlation
local function rankit(t)
  local idx = {}
  for j = 1, #t do idx[j] = j end
  table.sort(idx, function(a, b)
    if t[a] == t[b] then return a < b end
    return t[a] < t[b] end)
  local out, j = {}, 1
  while j <= #idx do
    local k = j
    while k < #idx and t[idx[k + 1]] == t[idx[j]] do k = k + 1 end
    local avg = (j + k) / 2
    for m = j, k do out[idx[m]] = avg end
    j = k + 1 end
  return out end

local function pearson(a, b)
  local n, ma, mb = #a, 0, 0
  for j = 1, n do ma, mb = ma + a[j], mb + b[j] end
  ma, mb = ma / n, mb / n
  local sab, saa, sbb = 0, 0, 0
  for j = 1, n do
    local da, db = a[j] - ma, b[j] - mb
    sab, saa, sbb = sab + da * db, saa + da * da, sbb + db * db end
  return sab / math.sqrt(saa * sbb + 1e-32) end

local rho = pearson(rankit(xs), rankit(ys))

-- compare lowest vs highest skill-move groups
local lo, hi = levels[1], levels[#levels]
local slo, shi = ezr.sorted(groups[lo]), ezr.sorted(groups[hi])
local differ = not ezr.same(slo, shi)
local mlo, mhi = median(groups[lo]), median(groups[hi])

print("")
print(("Spearman rho (skill moves vs OVR+): %.3f"):format(rho))
print(("lowest group (%s stars) median OVR %.1f vs highest (%s stars) %.1f"):format(
  ezr.show(lo), mlo, ezr.show(hi), mhi))
print(("statistically different (cohen+cliffs+ks): %s"):format(
  tostring(differ)))

local yes = rho >= 0.1 and mhi > mlo and differ
print("")
if yes then
  print("Answer: yes - more skill moves goes with higher overall ratings.")
else
  print("Answer: no - skill moves do not reliably mean higher ratings.")
end

print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
