-- step5.lua: "Why are the low-rated players low-rated?"
--   1. set keepers aside (their weak outfield stats come from their position)
--   2. buy 50 OVR+ labels, evenly spaced from weakest to strongest stats
--   3. call the bottom quarter of those "low-rated"
--   4. blame a stat if the low-rated fall far short on it AND it moves with
--      rating; then check how stable that ranking is by resampling
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local BUDGET, LOWSHARE, TRIALS = 50, 0.25, 1000

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))
local at = {}
for i, name in ipairs(tbl.cols.names) do at[name] = i end

local function get(row, name) return tonumber(row[at[name]]) end

local function isKeeper(row)
  local function v(name) return get(row, name) or 0 end
  return v("GK Diving") > 40 and v("GK Reflexes") > 40
     and v("Finishing") < 35 and v("Dribbling") < 45
     and v("Standing Tackle") < 40 and v("GK Diving") % 1 == 0 end

local outfield, keepers = {}, 0
for i, row in ipairs(tbl.rows) do
  if isKeeper(row) then keepers = keepers + 1
  else outfield[#outfield+1] = i end end

-- candidate causes: every free column except keeper skills and the six
-- summary columns (PAC, SHO, ...), which only repeat the detailed stats
local SUMMARY = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true}
local stats = {}
for _, c in ipairs(tbl.cols.x) do
  if not c.name:find"^GK " and not SUMMARY[c.name] then
    local num = ezr.Num(c.name)
    for _, i in ipairs(outfield) do num:add(tonumber(tbl.rows[i][c.at]) or "?") end
    stats[#stats+1] = {name=c.name, at=c.at, mu=num.mu, sd=num:div()} end end

local function value(i, s) return tonumber(tbl.rows[i][s.at]) or s.mu end

-- choose whom to label: evenly spaced over general ability
local function ability(i)
  local sum, n = 0, 0
  for _, s in ipairs(stats) do
    if s.name ~= "Weak foot" and s.name ~= "Skill moves" then
      sum, n = sum + value(i, s), n + 1 end end
  return sum / n end

local ordered = ezr.keysort(outfield, ability)
local K = math.min(BUDGET, #ordered)
local sample = {}
for k = 1, K do
  local i = ordered[math.floor((k - 0.5) * #ordered / K) + 1]
  sample[k] = {id = i, ovr = oracle.label(i - 1)["OVR+"]} end

sample = ezr.keysort(sample, function(r) return r.ovr end)
local cut = sample[math.max(1, math.floor(LOWSHARE * K))].ovr
local low, rest = {}, {}
for _, r in ipairs(sample) do
  table.insert(r.ovr <= cut and low or rest, r) end

-- for one stat: averages of both groups, link with rating, and blame
local function judge(s, lows, others)
  local a, b = ezr.Num(), ezr.Num()
  local x, y, both = ezr.Num(), ezr.Num(), {}
  for _, r in ipairs(lows) do a:add(value(r.id, s)); both[#both+1] = r end
  for _, r in ipairs(others) do b:add(value(r.id, s)); both[#both+1] = r end
  for _, r in ipairs(both) do x:add(value(r.id, s)); y:add(r.ovr) end
  local cov = 0
  for _, r in ipairs(both) do
    cov = cov + (value(r.id, s) - x.mu) * (r.ovr - y.mu) end
  local den = (#both - 1) * x:div() * y:div()
  local link = den > 0 and cov / den or 0
  local gap = s.sd > 0 and (b.mu - a.mu) / s.sd or 0
  local blame = math.max(0, gap) * math.max(0, link)
  return {name=s.name, low=a.mu, rest=b.mu, gap=gap, link=link, blame=blame} end

local function rank(lows, others)
  local out = {}
  for _, s in ipairs(stats) do out[#out+1] = judge(s, lows, others) end
  return ezr.keysort(out, function(v) return -v.blame end) end

local ranked = rank(low, rest)

-- how often does each stat stay in the top 3 if we resample the players?
local function redraw(list)
  local out = {}
  for k = 1, #list do out[k] = list[ezr.rand(#list)] end
  return out end

local hits = {}
for _ = 1, TRIALS do
  local again = rank(redraw(low), redraw(rest))
  for k = 1, 3 do
    hits[again[k].name] = (hits[again[k].name] or 0) + 1 end end

local function average(list)
  local num = ezr.Num()
  for _, r in ipairs(list) do num:add(r.ovr) end
  return num.mu end

print(("Players: %d (%d outfield, %d keepers set aside)."):format(
  #tbl.rows, #outfield, keepers))
print(("Ratings bought: %d of %d."):format(oracle.spent(), BUDGET))
print(("Low-rated means rating %d or less: %d checked players, average %.1f."):format(
  cut, #low, average(low)))
print(("The other %d checked players average %.1f."):format(#rest, average(rest)))

print("\nWhere the low-rated fall short (most to blame first):")
print("stat                  low-rated  others  gap(sd)  link  blame  stays top 3")
for k = 1, 8 do
  local v = ranked[k]
  print(("%-22s %8.1f %7.1f %8.2f %5.2f %6.2f %11.0f%%"):format(
    v.name, v.low, v.rest, v.gap, v.link, v.blame,
    100 * (hits[v.name] or 0) / TRIALS)) end

print("\nShort answer: compared with other outfield players, the low-rated ones")
print("are held back most by:")
for k = 1, 3 do
  local v = ranked[k]
  print(("  %d. %s: %.0f on average, against %.0f for the rest"):format(
    k, v.name, v.low, v.rest)) end
print("\ngap(sd) = shortfall in standard deviations; link = correlation with rating;")
print("blame = gap x link. These are associations in a small sample, not proof of")
print("cause. Related stats rise and fall together, so close ranks can swap.")
print("This says nothing about why keepers are rated low.")

print(('{"stats": ["%s", "%s", "%s"]}'):format(
  ranked[1].name, ranked[2].name, ranked[3].name))
