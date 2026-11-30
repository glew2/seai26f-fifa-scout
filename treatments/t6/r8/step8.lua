-- step8.lua: "Which one stat should this youngster work on to raise his rating?"
-- Reuses step 2's rating model (outfield and goalkeeper). Each youngster is
-- copied once per stat, with that stat raised by 10 points. Step 2 is given
-- these copies as its "new players", and the largest rise in guessed OVR wins.
package.path = (arg[0]:gsub("[^/\\]*$", "")) .. "?.lua;" .. package.path
local ezr = require"ezr"

local ids = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local STEP = 10

local data, names, at = {}, nil, {}
for row in ezr.csv("../../../data/scout1000.csv") do
  if names then ezr.push(data, row) else names = row end end
for j, name in ipairs(names) do at[name] = j end

-- Headline stats are weighted averages of detailed stats, so raising a
-- detailed stat must raise its headline too.
local outfield = {
  PAC = {Acceleration = .45, ["Sprint Speed"] = .55},
  SHO = {Positioning = .05, Finishing = .45, ["Shot Power"] = .2,
         ["Long Shots"] = .2, Volleys = .05, Penalties = .05},
  PAS = {Vision = .2, Crossing = .2, ["Free Kick Accuracy"] = .05,
         ["Short Passing"] = .35, ["Long Passing"] = .15, Curve = .05},
  DRI = {Agility = .1, Balance = .05, Reactions = .05,
         ["Ball Control"] = .3, Dribbling = .5},
  DEF = {Interceptions = .2, ["Heading Accuracy"] = .1,
         ["Def Awareness"] = .3, ["Standing Tackle"] = .3,
         ["Sliding Tackle"] = .1},
  PHY = {Jumping = .05, Stamina = .25, Strength = .5, Aggression = .2}}
local keeping = {
  PAC = {["GK Diving"] = 1}, SHO = {["GK Handling"] = 1},
  PAS = {["GK Kicking"] = 1}, DRI = {["GK Reflexes"] = 1},
  PHY = {["GK Positioning"] = 1}}
local fixed = {PAC = true, SHO = true, PAS = true, DRI = true, DEF = true,
               PHY = true, ["Weak foot"] = true, ["Skill moves"] = true,
               ["OVR+"] = true, ["Age-"] = true}

local variants, plan = {names}, {}
for _, id in ipairs(ids) do
  local row = data[id + 1]
  local keeper = row[at.PAC] == row[at["GK Diving"]] and
                 row[at.SHO] == row[at["GK Handling"]]
  ezr.push(variants, row)
  local p = {id = id, keeper = keeper, base = #variants - 1, tries = {}}
  for _, name in ipairs(names) do
    local gk = name:find"^GK " ~= nil
    local usable = not fixed[name] and
                   ((keeper and (gk or name == "Reactions")) or
                    (not keeper and not gk))
    local v = row[at[name]]
    if usable and v ~= "?" and v < 99 then
      local more = ezr.copy(row)
      local d = math.min(STEP, 99 - v)
      more[at[name]] = v + d
      for head, parts in pairs(keeper and keeping or outfield) do
        if parts[name] then
          more[at[head]] = more[at[head]] + parts[name] * d end end
      ezr.push(variants, more)
      ezr.push(p.tries, {name = name, from = v, add = d, at = #variants - 1}) end end
  ezr.push(plan, p) end

-- Run step 2 quietly on our copies. It passes each unrounded guess through
-- math.min(99, guess), which is where we pick the guesses up.
local csv, say, min, guesses = ezr.csv, print, math.min, {}
ezr.csv = function(file)
  if file:find"guess_reports" then return ezr.iter(variants) end
  return csv(file) end
math.min = function(a, b, ...)
  if a == 99 then ezr.push(guesses, b) end
  return min(a, b, ...) end
print = function() end
require"step2"
print, ezr.csv, math.min = say, csv, min
assert(#guesses == #variants - 1, "could not collect step 2's guesses")

print(("Labels bought: %d of 50 (all via step 2)"):format(
      require"oracle".spent()))
print(("Each stat is raised by up to %d points, one at a time.\n"):format(STEP))

local json = {}
for _, p in ipairs(plan) do
  local base = guesses[p.base]
  for _, t in ipairs(p.tries) do
    -- compare gains per full step, but a stat near 99 has less room to grow
    t.gain = guesses[t.at] - base end
  local best = ezr.keysort(p.tries, function(t) return -t.gain end)
  print(("Player %d (%s, guessed OVR %.1f): work on %s"):format(
        p.id, p.keeper and "keeper" or "outfield", base, best[1].name))
  for _, t in ipairs(ezr.slice(best, 1, 3)) do
    print(("    %-20s %2d -> %2d  guessed OVR %+.2f"):format(
          t.name, t.from, t.from + t.add, t.gain)) end
  ezr.push(json, ('"%d": "%s"'):format(p.id, best[1].name)) end

print("\nThese are model estimates from 50 labelled players. They show which")
print("stats go with higher ratings, not proof of what training will do.")
print('{"advice": {' .. table.concat(json, ", ") .. '}}')
