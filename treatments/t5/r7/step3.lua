-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- 1) Goalkeepers are set aside: they hardly use skill moves and are rated
--    on different stats, so mixing them in would distort the comparison.
-- 2) Skill moves is a free column, so we spread the 50 labels evenly over
--    its levels (rare levels would be missed by plain random sampling).
-- 3) Fit rating against skill moves, and shuffle the ratings many times
--    to see whether a slope that steep could easily be luck.
local ezr    = require"ezr"
local oracle = require"oracle"

local DATA   = "../../../data/scout1000.csv"
local BUDGET = 50
local SHUFFLES = 10000

ezr.srand(ezr.the.seed)

local src = ezr.csv(DATA)
local names = src()
local at = {}
for j, n in ipairs(names) do at[n] = j end

local function isKeeper(r)
  return r[at["GK Diving"]] == r[at.PAC]
     and r[at["GK Handling"]] == r[at.SHO]
     and r[at["GK Kicking"]] == r[at.PAS]
end

local groups, levels, outfield, keepers, k = {}, {}, 0, 0, 0
for r in src do
  if isKeeper(r) then
    keepers = keepers + 1
  else
    local s = r[at["Skill moves"]]
    if type(s) == "number" then
      if not groups[s] then
        groups[s] = {}
        levels[#levels + 1] = s
      end
      table.insert(groups[s], {id = k, skill = s, react = r[at.Reactions]})
      outfield = outfield + 1
    end
  end
  k = k + 1
end
table.sort(levels)

-- share the labels out one at a time, so small levels give all they have
local take, left = {}, math.min(BUDGET, outfield)
for _, s in ipairs(levels) do take[s] = 0 end
while left > 0 do
  for _, s in ipairs(levels) do
    if left > 0 and take[s] < #groups[s] then
      take[s] = take[s] + 1
      left = left - 1
    end
  end
end

local lab, mean = {}, {}
for _, s in ipairs(levels) do
  local sum = 0
  for _, p in ipairs(ezr.some(groups[s], take[s])) do
    p.ovr = oracle.label(p.id)["OVR+"]
    lab[#lab + 1] = p
    sum = sum + p.ovr
  end
  if take[s] > 0 then mean[s] = sum / take[s] end
end

local function column(key)
  local t = {}
  for i, p in ipairs(lab) do t[i] = p[key] end
  return t
end

-- what is left of ys after removing a straight-line fit on xs
local function residual(xs, ys)
  local mx, my, n = 0, 0, #xs
  for i = 1, n do mx, my = mx + xs[i] / n, my + ys[i] / n end
  local sxy, sxx = 0, 0
  for i = 1, n do
    sxy = sxy + (xs[i] - mx) * (ys[i] - my)
    sxx = sxx + (xs[i] - mx) ^ 2
  end
  local b = sxy / (sxx + 1e-32)
  local out = {}
  for i = 1, n do out[i] = ys[i] - my - b * (xs[i] - mx) end
  return out, b
end

local skill, ovr, react = column"skill", column"ovr", column"react"
local _, slope = residual(skill, ovr)

-- one-sided permutation test: how often does chance give a slope this big?
local hits = 0
for _ = 1, SHUFFLES do
  local _, b = residual(skill, ezr.shuffle(ovr))
  if b >= slope then hits = hits + 1 end
end
local p = (hits + 1) / (SHUFFLES + 1)

-- extra check: the same slope among players with equal Reactions
local _, same = residual(residual(react, skill), residual(react, ovr))

local yes = slope > 0 and p < 0.05

print("Do players with more skill moves have higher ratings?")
print(("Labels bought: %d (outfield players only; %d keepers set aside)")
  :format(oracle.spent(), keepers))
print("")
print(("%11s %8s %8s %9s"):format("skill moves", "players", "labelled",
  "mean OVR"))
for _, s in ipairs(levels) do
  print(("%11d %8d %8d %9s"):format(s, #groups[s], take[s],
    mean[s] and ("%.1f"):format(mean[s]) or "-"))
end
print("")
print(("Trend: %+.2f rating points per extra skill-move star"):format(slope))
print(("Chance of a trend this strong by luck alone: %.4f"):format(p))
print(("Trend after allowing for Reactions: %+.2f points per star"):format(same))
print("")
if yes then
  print("Answer: yes. Outfield players with more skill moves tend to rate higher.")
else
  print("Answer: no. The labels show no reliable rise in rating with skill moves.")
end
print("Caution: this is a tendency, not proof that learning tricks raises a")
print("rating, and it does not hold for every individual player. Levels with")
print("few labelled players have uncertain means.")
print(('{"verdict": "%s"}'):format(yes and "yes" or "no"))
