-- step4.lua: "Tell me right away if each new player is worth a closer look"
--   "Worth a closer look" = like step 1, unusually good AND young.
--   1. buy 50 labels from scout1000, spread over positions and ability levels
--   2. fit small ridge models that guess OVR+ and Age- from the free columns
--   3. read new reports one at a time; flag a player if his guessed mix of
--      rating and youth ranks in the best 10% of everyone seen before him
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local BUDGET, GKS, SHARE = 50, 6, 0.10

local tbl = ezr.Tbl(ezr.csv(FILE))

local function player(names, row)
  local p = {}
  for at, name in ipairs(names) do p[name] = tonumber(row[at]) end
  return p end

-- approximate importance of each stat in each position
local ROLES = {
  {"striker", {Finishing=18, Positioning=13, ["Shot Power"]=10,
    ["Heading Accuracy"]=10, ["Ball Control"]=10, Dribbling=7, Reactions=8,
    ["Short Passing"]=5, ["Long Shots"]=3, Volleys=2, Strength=5,
    ["Sprint Speed"]=5, Acceleration=4}},
  {"winger", {Finishing=10, Dribbling=16, ["Ball Control"]=14, Crossing=9,
    ["Short Passing"]=9, Positioning=9, Acceleration=7, ["Sprint Speed"]=6,
    Agility=3, Vision=6, Reactions=7, ["Long Shots"]=4}},
  {"playmaker", {["Short Passing"]=16, ["Ball Control"]=15, Vision=14,
    Dribbling=13, Positioning=9, Reactions=7, Finishing=7, ["Long Shots"]=5,
    Acceleration=4, Agility=3, ["Sprint Speed"]=3, ["Long Passing"]=4}},
  {"midfield", {["Short Passing"]=17, ["Long Passing"]=13, Vision=13,
    ["Ball Control"]=14, Dribbling=7, Reactions=8, Interceptions=5,
    Positioning=6, Stamina=6, ["Standing Tackle"]=5, ["Long Shots"]=4,
    Finishing=2}},
  {"holding", {["Short Passing"]=14, Interceptions=14, ["Standing Tackle"]=12,
    ["Def Awareness"]=9, ["Ball Control"]=10, ["Long Passing"]=10,
    Reactions=7, Stamina=6, ["Sliding Tackle"]=5, Strength=4, Aggression=5,
    Vision=4}},
  {"centreback", {["Def Awareness"]=14, ["Standing Tackle"]=17,
    ["Sliding Tackle"]=10, ["Heading Accuracy"]=10, Strength=10,
    Interceptions=13, Aggression=7, Reactions=5, ["Short Passing"]=5,
    ["Ball Control"]=4, Jumping=3, ["Sprint Speed"]=2}},
  {"fullback", {["Sliding Tackle"]=14, ["Standing Tackle"]=11,
    Interceptions=12, ["Def Awareness"]=8, Crossing=9, Stamina=8, Reactions=8,
    ["Sprint Speed"]=7, Acceleration=5, ["Ball Control"]=7,
    ["Short Passing"]=7, ["Heading Accuracy"]=4}}}

local GK = {["GK Diving"]=21, ["GK Handling"]=21, ["GK Kicking"]=5,
            ["GK Positioning"]=21, ["GK Reflexes"]=21, Reactions=11}

local function weighted(p, weights)
  local s, n = 0, 0
  for name, w in pairs(weights) do
    if p[name] then s, n = s + w * p[name], n + w end end
  return n > 0 and s / n or 0 end

local function isKeeper(p)
  local function v(name) return p[name] or 0 end
  return v("GK Diving") > 40 and v("GK Reflexes") > 40
     and v("Finishing") < 35 and v("Dribbling") < 45
     and v("Standing Tackle") < 40 and v("GK Diving") % 1 == 0 end

local function describe(p)
  p.keeper = isKeeper(p)
  if p.keeper then
    p.score, p.role = weighted(p, GK), 0
  else
    p.score, p.role = -1, 1
    for k, r in ipairs(ROLES) do
      local s = weighted(p, r[2])
      if s > p.score then p.score, p.role = s, k end end end
  return p end

-- free columns used by the models (keeper stats are summed up in p.score)
local STATS = {}
for _, c in ipairs(tbl.cols.x) do
  if not c.name:find"^GK " then
    STATS[#STATS+1] = {name = c.name, mu = c.mu, sd = c:div()} end end

-- features, each with a ridge penalty (small penalty = trusted more)
local function ovrFeatures(p)
  local x, pen = {}, {}
  local function put(v, l) x[#x+1] = v; pen[#pen+1] = l end
  put(1, 1e-6)
  put((p.score - 65) / 10, 0.01)
  put(((p.Reactions or 65) - 65) / 10, 1)
  if p.keeper then return x, pen end
  put(((p.Composure or 65) - 65) / 10, 4)
  put(((p.score - 65) / 10)^2, 5)
  for k = 1, #ROLES do put(p.role == k and 1 or 0, 3) end
  for _, s in ipairs(STATS) do put(((p[s.name] or 60) - 60) / 10, 40) end
  return x, pen end

local function ageFeatures(p)
  local x, pen = {}, {}
  local function put(v, l) x[#x+1] = v; pen[#pen+1] = l end
  put(1, 1e-6)
  put(p.keeper and 1 or 0, 3)
  put((p.score - 65) / 10, 10)
  for _, s in ipairs(STATS) do
    local v = p[s.name]
    put((v and s.sd > 0) and (v - s.mu) / s.sd or 0, 25) end
  return x, pen end

local function solve(A, b)
  local n = #b
  for i = 1, n do
    for k = i+1, n do
      local f = A[k][i] / A[i][i]
      for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
      b[k] = b[k] - f * b[i] end end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i+1, n do s = s - A[i][j] * w[j] end
    w[i] = s / A[i][i] end
  return w end

local function fit(rows, features, key)
  local _, pen = features(rows[1].p)
  local n, A, b = #pen, {}, {}
  for i = 1, n do
    A[i], b[i] = {}, 0
    for j = 1, n do A[i][j] = i == j and pen[i] or 0 end end
  for _, r in ipairs(rows) do
    local x = features(r.p)
    for i = 1, n do
      b[i] = b[i] + x[i] * r[key]
      for j = 1, n do A[i][j] = A[i][j] + x[i] * x[j] end end end
  local w = solve(A, b)
  return function(p)
    local x, s = features(p), 0
    for i = 1, n do s = s + w[i] * x[i] end
    return s end end

-- 1. choose whom to label, then buy
local pool, keepers, others = {}, {}, {}
for i, row in ipairs(tbl.rows) do
  local p = describe(player(tbl.cols.names, row))
  p.id = i
  pool[i] = p
  table.insert(p.keeper and keepers or others, p) end

local function spread(list, k)
  list = ezr.keysort(list, function(p) return p.role * 1000 + p.score end)
  local out = {}
  k = math.min(k, #list)
  for j = 1, k do
    out[j] = list[math.floor((j - 0.5) * #list / k) + 1] end
  return out end

local all, gkRows, outRows = {}, {}, {}
local function buy(list, into)
  for _, p in ipairs(list) do
    local got = oracle.label(p.id - 1)
    local r = {p = p, ovr = got["OVR+"], age = got["Age-"]}
    into[#into+1] = r
    all[#all+1] = r end end

local nk = math.min(GKS, #keepers)
buy(spread(keepers, nk), gkRows)
buy(spread(others, BUDGET - nk), outRows)

-- 2. models
local outModel = fit(outRows, ovrFeatures, "ovr")
local gkModel  = #gkRows > 0 and fit(gkRows, ovrFeatures, "ovr") or outModel
local ageModel = fit(all, ageFeatures, "age")

local OVR, AGE = ezr.Num("OVR+"), ezr.Num("Age-")
for _, r in ipairs(all) do OVR:add(r.ovr); AGE:add(r.age) end

local function judge(p)
  local ovr = (p.keeper and gkModel or outModel)(p)
  ovr = math.max(40, math.min(99, ovr))
  local age = math.max(16, math.min(42, ageModel(p)))
  local a, b = 1 - OVR:norm(ovr), AGE:norm(age)
  return math.sqrt((a*a + b*b) / 2), ovr, age end

-- honest error estimate: leave one labelled player out at a time
local function loo(rows, features, key)
  local err = 0
  for i = 1, #rows do
    local rest = {}
    for j, r in ipairs(rows) do if j ~= i then rest[#rest+1] = r end end
    err = err + math.abs(fit(rest, features, key)(rows[i].p) - rows[i][key]) end
  return err / #rows end

print(("Labels bought: %d of %d."):format(oracle.spent(), BUDGET))
print(("Typical guessing error: rating %.1f points (outfield), age %.1f years.")
  :format(loo(outRows, ovrFeatures, "ovr"), loo(all, ageFeatures, "age")))
print(("A player is flagged if he ranks in the best %d%% of all seen so far.")
  :format(SHARE * 100))

-- 3. the bar starts from scout1000 and grows with each report
local seen = {}
for i, p in ipairs(pool) do seen[i] = (judge(p)) end
table.sort(seen)

local function remember(d)
  local lo, hi = 1, #seen + 1
  while lo < hi do
    local mid = math.floor((lo + hi) / 2)
    if seen[mid] < d then lo = mid + 1 else hi = mid end end
  table.insert(seen, lo, d) end

print("\n row  position    rating?  age?  decision")
local nextRow = ezr.csv(STREAM)
local header  = nextRow()
local flagged, i = {}, 0
for row in nextRow do
  local p = describe(player(header, row))
  local d, ovr, age = judge(p)
  local bar = seen[math.max(1, math.floor(SHARE * #seen))]
  local yes = d <= bar
  if yes then flagged[#flagged+1] = i end
  print(("%4d  %-10s %7.1f %5.1f  %s"):format(
    i, p.keeper and "keeper" or ROLES[p.role][1], ovr, age,
    yes and "LOOK CLOSER" or "pass"))
  io.flush()
  remember(d) -- only after deciding
  i = i + 1 end

print(("\nFlagged %d of %d reports."):format(#flagged, i))
print("Ratings and ages above are guesses, not verified; age guesses are rough.")
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
