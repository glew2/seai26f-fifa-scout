-- step3.lua: "Do players with more skill moves really have higher ratings?"
--   1. set keepers aside (they get low skill moves because of their position)
--   2. buy 50 OVR+ labels, shared evenly over the skill-move levels
--   3. compare levels, then check that the trend is more than luck
--      (permutation test and bootstrap range)
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local TRIALS = 5000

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

-- group outfield players by number of skill moves
local groups, levels, keepers, outfield = {}, {}, 0, 0
for i, row in ipairs(tbl.rows) do
  local s = get(row, "Skill moves")
  if isKeeper(row) then
    keepers = keepers + 1
  elseif s then
    if not groups[s] then groups[s] = {}; levels[#levels+1] = s end
    table.insert(groups[s], i)
    outfield = outfield + 1 end end
table.sort(levels)

-- share the budget: one label per level in turn, until spent
local take, spent, moved = {}, 0, true
for _, s in ipairs(levels) do take[s] = 0 end
while spent < BUDGET and moved do
  moved = false
  for _, s in ipairs(levels) do
    if spent < BUDGET and take[s] < #groups[s] then
      take[s], spent, moved = take[s] + 1, spent + 1, true end end end

local sample = {}
for _, s in ipairs(levels) do
  for _, i in ipairs(ezr.some(groups[s], take[s])) do
    sample[#sample+1] = {
      skill = s,
      ovr   = oracle.label(i - 1)["OVR+"],
      -- each sampled player stands for this many real players
      w     = #groups[s] / take[s] } end end

-- weighted rating points gained per extra skill move
local function slope(rows, ys)
  local W, mx, my = 0, 0, 0
  for k, r in ipairs(rows) do
    local y = ys and ys[k] or r.ovr
    W, mx, my = W + r.w, mx + r.w * r.skill, my + r.w * y end
  mx, my = mx / W, my / W
  local sxy, sxx = 0, 0
  for k, r in ipairs(rows) do
    local y = ys and ys[k] or r.ovr
    sxy = sxy + r.w * (r.skill - mx) * (y - my)
    sxx = sxx + r.w * (r.skill - mx)^2 end
  return sxx > 0 and sxy / sxx or 0 end

print(("Players: %d (%d outfield, %d keepers set aside)."):format(
  #tbl.rows, outfield, keepers))
print(("Ratings bought: %d of %d."):format(oracle.spent(), BUDGET))
print("\nskill moves  players  checked  average rating  lowest  highest")
for _, s in ipairs(levels) do
  local num, lo, hi = ezr.Num(), math.huge, -math.huge
  for _, r in ipairs(sample) do
    if r.skill == s then
      num:add(r.ovr)
      lo, hi = math.min(lo, r.ovr), math.max(hi, r.ovr) end end
  if num.n > 0 then
    print(("%11d  %7d  %7d  %14.1f  %6d  %7d"):format(
      s, #groups[s], num.n, num.mu, lo, hi)) end end

local observed = slope(sample)

-- how often does shuffling the ratings give a trend this strong?
local ratings = {}
for k, r in ipairs(sample) do ratings[k] = r.ovr end
local extreme = 0
for _ = 1, TRIALS do
  if slope(sample, ezr.shuffle(ratings)) >= observed then
    extreme = extreme + 1 end end
local p = (extreme + 1) / (TRIALS + 1)

-- plausible range for the trend: resample within each skill level
local byLevel = {}
for _, r in ipairs(sample) do
  byLevel[r.skill] = byLevel[r.skill] or {}
  table.insert(byLevel[r.skill], r) end
local boots = {}
for t = 1, TRIALS do
  local again = {}
  for _, s in ipairs(levels) do
    local g = byLevel[s]
    if g then
      for _ = 1, #g do again[#again+1] = g[ezr.rand(#g)] end end end
  boots[t] = slope(again) end
table.sort(boots)
local low  = boots[math.floor(0.025 * TRIALS) + 1]
local high = boots[math.floor(0.975 * TRIALS)]

local yes = observed > 0 and p < 0.05 and low > 0

print(("\nTrend: %+.1f rating points per extra skill move (95%% range %+.1f to %+.1f).")
  :format(observed, low, high))
print(("Chance of a trend this strong if skill moves were unrelated: %.4f"):format(p))
if yes then
  print("Answer: YES. Outfield players with more skill moves tend to be rated higher.")
else
  print("Answer: NO. These labels do not show reliably higher ratings with more skill moves.")
end
print("Caution: this is an average tendency, not proof that tricks cause a higher")
print("rating, and it says nothing certain about any one player. Check the lowest")
print("and highest columns to see how much the levels overlap.")
print("Levels with only a few players give rough averages.")

print(yes and '{"verdict": "yes"}' or '{"verdict": "no"}')
