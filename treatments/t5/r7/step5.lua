-- step5.lua: "Why are the low-rated players low-rated?"
-- 1) Goalkeepers are set aside: they are judged on different stats.
-- 2) Buy 50 labels spread evenly from the weakest to the strongest all-round
--    players (judged by the free columns), so the sample stays representative.
-- 3) A stat is "to blame" when it moves closely with rating, so that players
--    who lack it tend to be rated low. Show how far low-rated players trail.
-- 4) Resample the labels many times to see how firm the top three is.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA   = "../../../data/scout1000.csv"
local BUDGET = 50
local BOOTS  = 1000

ezr.srand(ezr.the.seed)

local src = ezr.csv(DATA)
local names = src()
local at = {}
for j, n in ipairs(names) do at[n] = j end

-- left out: goals, keeper stats, and the six summary columns
-- (they are blends of the detailed stats, so they would count twice)
local SKIP = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true}
local stats = {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" and not n:find"^GK" and not SKIP[n] then
    stats[#stats + 1] = n
  end
end

local function isKeeper(r)
  return r[at["GK Diving"]] == r[at.PAC]
     and r[at["GK Handling"]] == r[at.SHO]
     and r[at["GK Kicking"]] == r[at.PAS]
end

local players, keepers, k = {}, 0, 0
for r in src do
  if isKeeper(r) then
    keepers = keepers + 1
  else
    players[#players + 1] = {id = k, row = r}
  end
  k = k + 1
end

local all = {}
for _, n in ipairs(stats) do
  all[n] = ezr.Num(n)
  for _, p in ipairs(players) do
    if type(p.row[at[n]]) == "number" then all[n]:add(p.row[at[n]]) end
  end
end

local function val(p, n)
  local v = p.row[at[n]]
  if type(v) ~= "number" then return all[n].mu end
  return v
end

for _, p in ipairs(players) do
  local s = 0
  for _, n in ipairs(stats) do
    s = s + (val(p, n) - all[n].mu) / (all[n]:div() + 1e-32)
  end
  p.level = s
end

local order = ezr.keysort(players, function(p) return p.level end)
local lab = {}
local m = math.min(BUDGET, #order)
for i = 1, m do
  local p = order[math.floor((i - 0.5) * #order / m) + 1]
  p.ovr = oracle.label(p.id)["OVR+"]
  lab[#lab + 1] = p
end

local function corr(sample, n)
  local mx, my, m1 = 0, 0, #sample
  for _, p in ipairs(sample) do
    mx, my = mx + val(p, n) / m1, my + p.ovr / m1
  end
  local sxy, sxx, syy = 0, 0, 0
  for _, p in ipairs(sample) do
    local dx, dy = val(p, n) - mx, p.ovr - my
    sxy, sxx, syy = sxy + dx * dy, sxx + dx * dx, syy + dy * dy
  end
  return sxy / (math.sqrt(sxx * syy) + 1e-32)
end

local function rank(sample)
  local r = {}
  for _, n in ipairs(stats) do r[n] = corr(sample, n) end
  return ezr.keysort(stats, function(n) return -r[n] end), r
end

local ranked, r = rank(lab)

-- how often does each stat land in the top three on resampled labels?
local top = {}
for _ = 1, BOOTS do
  local sample = {}
  for i = 1, #lab do sample[i] = lab[ezr.rand(#lab)] end
  local order3 = rank(sample)
  for j = 1, 3 do top[order3[j]] = (top[order3[j]] or 0) + 1 end
end

-- low-rated = the bottom third of the labelled players
local byOvr = ezr.keysort(lab, function(p) return p.ovr end)
local cut = math.floor(#byOvr / 3)
local low, rest = ezr.slice(byOvr, 1, cut), ezr.slice(byOvr, cut + 1)

local function mean(t, f)
  return ezr.sum(t, f) / #t
end

local function ovr(p) return p.ovr end

print("Why are the low-rated players low-rated?")
print(("Labels bought: %d (outfield players only; %d keepers set aside)")
  :format(oracle.spent(), keepers))
print(("Low-rated = bottom third of labelled players: mean OVR %.1f vs %.1f")
  :format(mean(low, ovr), mean(rest, ovr)))
print("")
print("link = how closely the stat moves with rating (1 is perfectly)")
print("firm = how often it stays in the top three when labels are resampled")
print("")
print(("%-20s %6s %6s %6s %6s %6s"):format(
  "stat", "low", "others", "gap", "link", "firm"))
for j = 1, 8 do
  local n = ranked[j]
  local function get(p) return val(p, n) end
  local a, b = mean(low, get), mean(rest, get)
  print(("%-20s %6.1f %6.1f %6.1f %6.2f %5.0f%%"):format(
    n, a, b, b - a, r[n], 100 * (top[n] or 0) / BOOTS))
end
print("")
print(("Answer: mostly weak %s, then %s, then %s."):format(
  ranked[1], ranked[2], ranked[3]))
print("Caution: these stats go together with low ratings; that does not prove")
print("they cause them. Many stats rise and fall together, so close ranks may")
print("swap. Goalkeepers are not covered by this answer.")
print(('{"stats": ["%s", "%s", "%s"]}'):format(
  ranked[1], ranked[2], ranked[3]))
