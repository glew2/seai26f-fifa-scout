-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- 1. Goalkeepers are set aside: their role gives them few skill moves, so
--    mixing them in would compare job types rather than trick ability.
-- 2. Buy 50 outfield labels, spread as evenly as possible over the
--    skill-move levels, picking at random within each level.
-- 3. Fit a trend of OVR on skill moves and test it by shuffling.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local BUDGET, SHUFFLES, ALPHA = 50, 5000, 0.05
ezr.srand(ezr.the.seed)

---------------------------------------------------------------- data
local src = ezr.csv(FILE)
local names, players = src(), {}
for cells in src do
  local r = {id = #players}
  for j, name in ipairs(names) do
    if type(cells[j]) == "number" then r[name] = cells[j] end
  end
  players[#players+1] = r
end

local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local function isKeeper(r)
  local seen = 0
  for _, n in ipairs(GK) do
    if r[n] then
      if r[n] % 1 ~= 0 then return false end
      seen = seen + 1
    end
  end
  if seen >= 2 then return true end
  return (r["Standing Tackle"] or 99) < 30 and (r["Finishing"] or 99) < 30
     and (r["Dribbling"] or 99) < 35
end

local groups, levels, keepers, outfield = {}, {}, 0, 0
for _, r in ipairs(players) do
  if isKeeper(r) then
    keepers = keepers + 1
  elseif r["Skill moves"] then
    local s = r["Skill moves"]
    if not groups[s] then groups[s] = {}; levels[#levels+1] = s end
    table.insert(groups[s], r)
    outfield = outfield + 1
  end
end
table.sort(levels)

---------------------------------------------------------------- whom to label
local quota, left = {}, math.min(BUDGET, outfield)
for _, s in ipairs(levels) do quota[s] = 0 end
while left > 0 do
  for _, s in ipairs(levels) do
    if left > 0 and quota[s] < #groups[s] then
      quota[s], left = quota[s] + 1, left - 1
    end
  end
end

local sample, byLevel = {}, {}
for _, s in ipairs(levels) do
  byLevel[s] = {}
  local mixed = ezr.shuffle(groups[s])
  for j = 1, quota[s] do
    local r = mixed[j]
    local ovr = oracle.label(r.id)["OVR+"]
    sample[#sample+1] = {x = s, y = ovr, react = r["Reactions"]}
    table.insert(byLevel[s], ovr)
  end
end

---------------------------------------------------------------- statistics
local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return s / #t
end

local function slope(x, y)
  local mx, my, sxy, sxx = mean(x), mean(y), 0, 0
  for i = 1, #x do
    sxy = sxy + (x[i] - mx) * (y[i] - my)
    sxx = sxx + (x[i] - mx)^2
  end
  return sxx > 0 and sxy / sxx or 0
end

local X, Y = {}, {}
for i, p in ipairs(sample) do X[i], Y[i] = p.x, p.y end
local b = slope(X, Y)

-- how often does chance alone give a rise at least this steep?
local hits = 0
for _ = 1, SHUFFLES do
  if slope(X, ezr.shuffle(Y)) >= b then hits = hits + 1 end
end
local pvalue = (hits + 1) / (SHUFFLES + 1)

-- bootstrap range for the slope
local boot = {}
for k = 1, SHUFFLES do
  local bx, by = {}, {}
  for i = 1, #X do
    local j = ezr.rand(#X)
    bx[i], by[i] = X[j], Y[j]
  end
  boot[k] = slope(bx, by)
end
table.sort(boot)
local lo = boot[math.floor(0.025 * SHUFFLES) + 1]
local hi = boot[math.floor(0.975 * SHUFFLES)]

-- same trend after removing what Reactions (a free stat) already explains
local function residuals(x, y)
  local m, mx, my, out = slope(x, y), mean(x), mean(y), {}
  for i = 1, #x do out[i] = y[i] - my - m * (x[i] - mx) end
  return out
end
local R, RX, RY = {}, {}, {}
for _, p in ipairs(sample) do
  if p.react then
    R[#R+1], RX[#RX+1], RY[#RY+1] = p.react, p.x, p.y
  end
end
local adjusted = slope(residuals(R, RX), residuals(R, RY))

---------------------------------------------------------------- report
local verdict = (b > 0 and pvalue < ALPHA) and "yes" or "no"

print("Do players with more skill moves really have higher ratings?")
print(("Labels bought: %d of %d players."):format(oracle.spent(), #players))
print(("Outfield players studied: %d (%d goalkeepers set aside)."):format(
      outfield, keepers))
print("")
print("skill moves  players in file  labelled  mean OVR  lowest  highest")
for _, s in ipairs(levels) do
  local t = ezr.sorted(byLevel[s])
  if #t > 0 then
    print(("%11d  %15d  %8d  %8.1f  %6d  %7d"):format(
          s, #groups[s], #t, mean(t), t[1], t[#t]))
  end
end
print("")
print(("Trend: %+.2f OVR points per extra skill move (95%% range %+.2f to %+.2f)."):format(
      b, lo, hi))
print(("Chance of a rise this steep from luck alone: p = %.4f."):format(pvalue))
print(("Among players with similar Reactions: %+.2f points per skill move."):format(
      adjusted))
print("")
if verdict == "yes" then
  print("Answer: yes. Outfield players with more skill moves tend to be rated higher.")
else
  print("Answer: no. These labels do not show a reliable rise in rating with skill moves.")
end
print("This is a tendency across players, not proof that learning tricks raises a rating,")
print("and single players can easily go against it.")
print(('{"verdict": "%s"}'):format(verdict))
