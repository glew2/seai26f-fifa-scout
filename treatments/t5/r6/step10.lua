-- step10.lua: "Does our scouting method beat just picking players at random?"
-- A fair race on equal money, within the 50 labels of one run:
--   * our method:  25 labels, chosen by ezr's active learner and then a ridge
--                  regression (the step 1 method, plus three skill features)
--   * random:      25 labels, players drawn blindly
-- Each side keeps its best 10 (high OVR, low age). A shuffle test asks how
-- often luck alone would give a lead as large as the method's.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE = "../../../data/scout1000.csv"
local EACH, EXPLORE, BATCH, LAMBDA = 25, 13, 3, 8
local TOP, SHUFFLES, ALPHA = 10, 10000, 0.05
ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(FILE))
local id = {}
for j, row in ipairs(tbl.rows) do id[row] = j - 1 end

-- draw the random side first, so nothing the method learns can touch it
local randomRows = ezr.some(tbl.rows, EACH)

---------------------------------------------------------------- our method
local bought, lab = {}, {}
tbl.model = true
tbl.label = function(self, row)
  local got = oracle.label(id[row])
  for _, y in ipairs(self.cols.y) do row[y.at] = y:add(got[y.name]) end
  bought[row] = true
  lab[#lab+1] = row
  return row
end

-- 1. explore
tbl:acquirer(EXPLORE)

-- 2. exploit
local GK = {["GK Diving"]=true, ["GK Handling"]=true, ["GK Kicking"]=true,
            ["GK Positioning"]=true, ["GK Reflexes"]=true}
local summaryCol = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true,
                    ["Weak foot"]=true, ["Skill moves"]=true}

local function features(row)
  local f, skills, keeping, named = {}, {}, {}, {}
  for k, c in ipairs(tbl.cols.x) do
    local v = row[c.at]
    f[k] = v == "?" and 0 or (v - c.mu) / (c:div() + 1e-32)
    if type(v) == "number" then
      named[c.name] = v
      if GK[c.name] then keeping[#keeping+1] = v
      elseif not summaryCol[c.name] then skills[#skills+1] = v end
    end
  end
  -- outfield players carry non-integer (filled-in) goalkeeping values
  local whole = 0
  for _, v in ipairs(keeping) do
    if v % 1 == 0 then whole = whole + 1 end
  end
  local use = whole >= 3 and keeping or skills
  table.sort(use, function(a, b) return a > b end)
  local able, n = 0, math.min(12, #use)
  for i = 1, n do able = able + use[i] / n end
  f[#f+1] = (able - 65) / 4
  f[#f+1] = ((named["Reactions"] or able) - able) / 4
  f[#f+1] = ((named["Composure"] or able) - able) / 4
  return f
end

local X = {}
for _, row in ipairs(tbl.rows) do X[row] = features(row) end

local function solve(A, b)
  local n = #b
  for p = 1, n do
    for r = p + 1, n do
      local m = A[r][p] / A[p][p]
      for c = p, n do A[r][c] = A[r][c] - m * A[p][c] end
      b[r] = b[r] - m * b[p]
    end
  end
  local w = {}
  for r = n, 1, -1 do
    local s = b[r]
    for c = r + 1, n do s = s - A[r][c] * w[c] end
    w[r] = s / A[r][r]
  end
  return w
end

local function ridge(rows, at)
  local n, d = #rows, #X[rows[1]]
  local ybar, xbar = 0, {}
  for k = 1, d do xbar[k] = 0 end
  for _, row in ipairs(rows) do
    ybar = ybar + row[at] / n
    for k = 1, d do xbar[k] = xbar[k] + X[row][k] / n end
  end
  local A, b = {}, {}
  for i = 1, d do
    A[i], b[i] = {}, 0
    for j = 1, d do A[i][j] = i == j and LAMBDA or 0 end
  end
  for _, row in ipairs(rows) do
    local z = {}
    for k = 1, d do z[k] = X[row][k] - xbar[k] end
    for i = 1, d do
      b[i] = b[i] + z[i] * (row[at] - ybar)
      for j = 1, d do A[i][j] = A[i][j] + z[i] * z[j] end
    end
  end
  local w = solve(A, b)
  return function(row)
    local s = ybar
    for k = 1, d do s = s + w[k] * (X[row][k] - xbar[k]) end
    return s
  end
end

while #lab < EACH do
  local model = {}
  for _, y in ipairs(tbl.cols.y) do model[y.name] = ridge(lab, y.at) end
  local pool, score = {}, {}
  for _, row in ipairs(tbl.rows) do
    if not bought[row] then
      pool[#pool+1] = row
      score[row] = ezr.minkowski(tbl.cols.y, function(y)
        return math.abs(y:norm(model[y.name](row)) - y.heaven) end)
    end
  end
  pool = ezr.keysort(pool, function(row) return score[row] end)
  for j = 1, math.min(BATCH, EACH - #lab, #pool) do tbl:label(pool[j]) end
end

---------------------------------------------------------------- one yardstick
-- Both sides are measured on scales set by the random players only, since
-- the method's own purchases lean towards strong, young players.
local ovrScale, ageScale = ezr.Num("OVR+"), ezr.Num("Age-")
local function player(row)
  local got = oracle.label(id[row])   -- free if already bought
  return {id = id[row], ovr = got["OVR+"], age = got["Age-"]}
end

local ours, theirs = {}, {}
for _, row in ipairs(randomRows) do
  local p = player(row)
  theirs[#theirs+1] = p
  ovrScale:add(p.ovr); ageScale:add(p.age)
end
for _, row in ipairs(lab) do ours[#ours+1] = player(row) end

for _, side in ipairs{ours, theirs} do
  for _, p in ipairs(side) do
    p.d = math.sqrt(((1 - ovrScale:norm(p.ovr))^2 + ageScale:norm(p.age)^2) / 2)
  end
  table.sort(side, function(a, b)
    if a.d == b.d then return a.id < b.id end
    return a.d < b.d
  end)
end

local function average(set, key, n)
  n = n or #set
  local s = 0
  for i = 1, n do s = s + set[i][key] / n end
  return s
end

---------------------------------------------------------------- is it luck?
local function topMean(values)
  table.sort(values)
  local s = 0
  for i = 1, TOP do s = s + values[i] / TOP end
  return s
end

local lead = average(theirs, "d", TOP) - average(ours, "d", TOP)
local all = {}
for _, p in ipairs(ours) do all[#all+1] = p.d end
for _, p in ipairs(theirs) do all[#all+1] = p.d end

local hits = 0
for _ = 1, SHUFFLES do
  local mixed = ezr.shuffle(all)
  local a, b = ezr.slice(mixed, 1, EACH), ezr.slice(mixed, EACH + 1)
  if topMean(b) - topMean(a) >= lead - 1e-12 then hits = hits + 1 end
end
local pvalue = (hits + 1) / (SHUFFLES + 1)

local wins = 0
for _, a in ipairs(ours) do
  for _, b in ipairs(theirs) do
    if a.d < b.d then wins = wins + 1
    elseif a.d == b.d then wins = wins + 0.5 end
  end
end
wins = wins / (#ours * #theirs)

local verdict = (lead > 0 and pvalue < ALPHA) and "yes" or "no"

---------------------------------------------------------------- report
print("Does our scouting method beat just picking players at random?")
print(("Labels bought: %d of %d players (%d per side; shared players cost once)."):
      format(oracle.spent(), #tbl.rows, EACH))
print("")
print("Best 10 of each side    mean OVR  mean age  mean distance to ideal (0=best)")
for _, s in ipairs{{"our method", ours}, {"random picking", theirs}} do
  print(("%-22s %9.1f %9.1f %10.3f"):format(
        s[1], average(s[2], "ovr", TOP), average(s[2], "age", TOP),
        average(s[2], "d", TOP)))
end
print("")
print("All 25 of each side")
for _, s in ipairs{{"our method", ours}, {"random picking", theirs}} do
  print(("%-22s %9.1f %9.1f %10.3f"):format(
        s[1], average(s[2], "ovr"), average(s[2], "age"), average(s[2], "d")))
end
print("")
print(("A player we chose beats a random one %.0f%% of the time (50%% = no better)."):
      format(100 * wins))
print(("Chance of a top-10 lead this large from luck alone: p = %.4f."):format(pvalue))
print("")
print("our picks:  row  OVR  age  distance")
local picks = {}
for i = 1, TOP do
  local p = ours[i]
  picks[i] = p.id
  print(("%15d %4d %4d %9.3f"):format(p.id, p.ovr, p.age, p.d))
end
print("")
if verdict == "yes" then
  print("Answer: yes. With the same number of labels, our method found clearly better players.")
else
  print("Answer: no. This race does not show that our method is reliably better than random.")
end
print("This is one race with one random draw, on this file and for this goal")
print("(high OVR, young). It does not test the other tools built in earlier steps.")
print(('{"verdict": "%s", "picks": [%s]}'):format(
      verdict, table.concat(picks, ", ")))
