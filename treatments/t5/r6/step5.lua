-- step5.lua: "Why are the low-rated players low-rated?"
-- 1. Goalkeepers are set aside: their outfield skills are low because of
--    their job, not because they are poor players.
-- 2. Buy 50 outfield labels: sort players by a rough ability guess made from
--    free columns, cut into 50 equal slices, pick one at random from each.
-- 3. "Low-rated" is the bottom third of the bought labels by OVR. Each skill
--    is blamed by how far that group trails the others, measured in typical
--    spreads (standard deviations) so that different skills compare fairly.
-- 4. Resample the labels to see how firm the top three are.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local BUDGET, LOW, BOOTS = 50, 1/3, 2000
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

-- Skills examined: detailed stats only. The six summary columns (PAC..PHY)
-- repeat them, GK columns do not apply, and goals are not explanations.
local skip = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
              ["Weak foot"]=true, ["Skill moves"]=true}
for _, n in ipairs(GK) do skip[n] = true end
local skills = {}
for _, n in ipairs(names) do
  if not skip[n] and not n:find"[+-]$" then skills[#skills+1] = n end
end

local outfield, keepers = {}, 0
for _, r in ipairs(players) do
  if isKeeper(r) then keepers = keepers + 1
  else outfield[#outfield+1] = r end
end

local spread = {}
for _, n in ipairs(skills) do
  local s = ezr.Num(n)
  for _, r in ipairs(outfield) do if r[n] then s:add(r[n]) end end
  spread[n] = s:div() + 1e-9
end

---------------------------------------------------------------- whom to label
-- rough ability: mean of a player's 12 best skills (works for any position)
local function ability(r)
  local t = {}
  for _, n in ipairs(skills) do if r[n] then t[#t+1] = r[n] end end
  table.sort(t, function(a, b) return a > b end)
  local s, m = 0, math.min(12, #t)
  for i = 1, m do s = s + t[i] end
  return m > 0 and s / m or 0
end

local ordered = ezr.keysort(outfield, ability)
local k = math.min(BUDGET, #ordered)
local sample = {}
for i = 1, k do
  local lo = math.floor((i - 1) * #ordered / k) + 1
  local hi = math.floor(i * #ordered / k)
  local r = ordered[ezr.rand(lo, hi)]
  sample[#sample+1] = {r = r, ovr = oracle.label(r.id)["OVR+"]}
end

---------------------------------------------------------------- blame
local function split(set)
  local s = ezr.keysort(set, function(p) return p.ovr end)
  local cut = math.floor(LOW * #s + 0.5)
  return ezr.slice(s, 1, cut), ezr.slice(s, cut + 1)
end

local function average(set, name)
  local s, m = 0, 0
  for _, p in ipairs(set) do
    if p.r[name] then s, m = s + p.r[name], m + 1 end
  end
  if m > 0 then return s / m end
end

local function blame(set)
  local low, rest = split(set)
  local out = {}
  for at, n in ipairs(skills) do
    local a, b = average(low, n), average(rest, n)
    local gap = (a and b) and (b - a) / spread[n] or 0
    out[#out+1] = {name = n, low = a or 0, rest = b or 0, gap = gap, at = at}
  end
  table.sort(out, function(u, v)
    if u.gap == v.gap then return u.at < v.at end
    return u.gap > v.gap
  end)
  return out, low, rest
end

local ranked, low, rest = blame(sample)

local top3 = {}
for _ = 1, BOOTS do
  local again = {}
  for i = 1, #sample do again[i] = sample[ezr.rand(#sample)] end
  local b = blame(again)
  for j = 1, 3 do top3[b[j].name] = (top3[b[j].name] or 0) + 1 end
end

---------------------------------------------------------------- report
local function meanOvr(set)
  local s = 0
  for _, p in ipairs(set) do s = s + p.ovr end
  return s / #set
end

print("Why are the low-rated players low-rated?")
print(("Labels bought: %d of %d players."):format(oracle.spent(), #players))
print(("Outfield players studied (%d goalkeepers set aside)."):format(keepers))
print(("Low-rated: %d labelled players, mean OVR %.1f. Others: %d, mean OVR %.1f.")
      :format(#low, meanOvr(low), #rest, meanOvr(rest)))
print("")
print("skill                 low-rated  others  points behind  gap(spreads)  in top 3")
for j = 1, 10 do
  local s = ranked[j]
  print(("%-21s %9.1f %7.1f %14.1f %13.2f %8.0f%%"):format(
        s.name, s.low, s.rest, s.rest - s.low, s.gap,
        100 * (top3[s.name] or 0) / BOOTS))
end
print("")
print(("Answer: low-rated players trail most in %s, then %s, then %s."):format(
      ranked[1].name, ranked[2].name, ranked[3].name))
print("\"In top 3\" shows how often a skill stays there when the labels are resampled;")
print("low percentages mean close calls. These are gaps that go with a low rating,")
print("not proof that they cause it.")
print(('{"stats": ["%s", "%s", "%s"]}'):format(
      ranked[1].name, ranked[2].name, ranked[3].name))
