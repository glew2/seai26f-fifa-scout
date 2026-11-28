-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- For each youngster we fit a LOCAL model of OVR+ on the players most like him.
-- This uses ridge regression on his 150 nearest neighbours, bagged 20 times.
-- A global model would give every player the same answer. A goalkeeper and a
-- winger improve through very different stats, so a local fit is a better match.
-- From the local slopes we ask: "if he added +5 to one stat (capped at 99),
-- how much would OVR+ rise?" The stat with the biggest predicted rise is the
-- advice. Bagging also tells us how stable that advice is.
-- Trainable stats: the detailed attributes and the GK attributes.
-- Not trainable:
--   * OVR+ (the target) and Age- (only a control).
--   * The six card summaries PAC/SHO/PAS/DRI/DEF/PHY. They are built from the
--     detailed stats, so improving them means improving those stats.
--   * Weak foot and Skill moves. They are 1..5 star scales, so +5 makes no sense.
--     They stay in the model as controls.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local floor, abs, sqrt = math.floor, math.abs, math.sqrt
local YOUTH  = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local K      = 150   -- neighbours in the local model
local BAGS   = 20    -- bootstrap fits
local LAMBDA = 3     -- ridge penalty
local STEP   = 5     -- training gain tried on each stat
local CAP    = 99    -- stats cannot pass this

local t = ezr.Tbl(ezr.csv(FILE))
local function num(v) return type(v) == "number" end

local ovr, age
for _, c in ipairs(t.cols.all) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing goal columns")

local SUMMARY = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true}
local FIXED   = {["Age-"]=true, ["Weak foot"]=true, ["Skill moves"]=true}

-- model features, and which of them are trainable
local feats, train = {}, {}
for _, c in ipairs(t.cols.all) do
  if c ~= ovr and not SUMMARY[c.name] then
    feats[#feats + 1] = c
    train[#feats] = not FIXED[c.name] end end
local F = #feats

local sd = {}
for j, c in ipairs(feats) do sd[j] = c:div() + 1e-32 end

local Z = {}
for _, r in ipairs(t.rows) do
  local v = {}
  for j, c in ipairs(feats) do
    local x = r[c.at]
    v[j] = num(x) and (x - c.mu) / sd[j] or 0 end
  Z[r] = v end

---------------------------------------------------------------
-- ridge regression (normal equations + Gaussian elimination)
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p = i
    for k = i + 1, n do
      if abs(A[k][i]) > abs(A[p][i]) then p = k end end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local f = A[k][i] / piv
      if f ~= 0 then
        for j = i, n do A[k][j] = A[k][j] - f * A[i][j] end
        b[k] = b[k] - f * b[i] end end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    local piv = A[i][i]
    if abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv end
  return x end

local function fit(rows)
  local n = F + 1
  local A, b = {}, {}
  for i = 1, n do
    A[i] = {}; b[i] = 0
    for j = 1, n do A[i][j] = 0 end end
  local x = {}
  for _, r in ipairs(rows) do
    x[1] = 1
    local z = Z[r]
    for j = 1, F do x[j + 1] = z[j] end
    local y = r[ovr.at]
    for i = 1, n do
      local xi, Ai = x[i], A[i]
      b[i] = b[i] + xi * y
      for j = i, n do Ai[j] = Ai[j] + xi * x[j] end end end
  for i = 1, n do for j = 1, i - 1 do A[i][j] = A[j][i] end end
  for i = 2, n do A[i][i] = A[i][i] + LAMBDA end
  return solve(A, b) end

-- predicted OVR gain per trainable stat, given weights w
local function gains(w, r)
  local g = {}
  for j, c in ipairs(feats) do
    if train[j] then
      local x = r[c.at]
      local room = num(x) and math.max(0, math.min(STEP, CAP - x)) or 0
      g[j] = (w[j + 1] / sd[j]) * room end end
  return g end

local function argmax(g)
  local bj
  for j = 1, F do
    if g[j] and (not bj or g[j] > g[bj]) then bj = j end end
  return bj end

---------------------------------------------------------------
local labelled = {}
for _, r in ipairs(t.rows) do
  if num(r[ovr.at]) then labelled[#labelled + 1] = r end end

print(("players: %d   model features: %d   trainable stats: %d"):format(
  #t.rows, F, (function() local n = 0
    for j = 1, F do if train[j] then n = n + 1 end end return n end)()))
print(("method: local ridge on %d nearest players, %d bootstrap fits; " ..
  "try +%d on one stat (max %d)"):format(K, BAGS, STEP, CAP))

-- global view, for contrast
do
  local w = fit(labelled)
  local s = {}
  for j = 1, F do
    if train[j] then s[#s + 1] = {j = j, v = w[j + 1] / sd[j] * STEP} end end
  s = ezr.keysort(s, function(x) return -x.v end)
  local parts = {}
  for k = 1, math.min(5, #s) do
    parts[k] = ("%s %+.2f"):format(feats[s[k].j].name, s[k].v) end
  print("global model, OVR gain per +" .. STEP .. ": " .. table.concat(parts, ", "))
  print("(one global answer for everyone; the local fits below are per player)")
end
print("")

print(("%5s %4s %4s  %-18s %5s %6s %6s  %s"):format(
  "row", "OVR", "Age", "work on", "now", "+OVR", "stable", "runners-up"))

local advice = {}
for _, id in ipairs(YOUTH) do
  local me = t.rows[id + 1]
  assert(me, "no such row " .. id)
  local zm = Z[me]
  local near = {}
  for _, r in ipairs(labelled) do
    if r ~= me then
      local d, zr = 0, Z[r]
      for j = 1, F do local e = zm[j] - zr[j]; d = d + e * e end
      near[#near + 1] = {d = d, r = r} end end
  near = ezr.keysort(near, function(x) return x.d end)
  local hood = {}
  for k = 1, math.min(K, #near) do hood[k] = near[k].r end

  local avg, votes = {}, {}
  for j = 1, F do if train[j] then avg[j] = 0 end end
  for _ = 1, BAGS do
    local sample = {}
    for k = 1, #hood do sample[k] = hood[ezr.rand(#hood)] end
    local g = gains(fit(sample), me)
    for j in pairs(avg) do avg[j] = avg[j] + g[j] / BAGS end
    local b = argmax(g)
    votes[b] = (votes[b] or 0) + 1 end

  local order = {}
  for j in pairs(avg) do order[#order + 1] = j end
  table.sort(order, function(a, b)
    if avg[a] == avg[b] then return a < b end
    return avg[a] > avg[b] end)
  local best = order[1]
  advice[id] = feats[best].name
  local ru = {}
  for k = 2, math.min(3, #order) do
    ru[#ru + 1] = ("%s %+.2f"):format(feats[order[k]].name, avg[order[k]]) end
  print(("%5d %4s %4s  %-18s %5s %+6.2f %5d%%  %s"):format(
    id, tostring(me[ovr.at]), tostring(me[age.at]), feats[best].name,
    tostring(floor(me[feats[best].at] + 0.5)), avg[best],
    floor(100 * (votes[best] or 0) / BAGS + 0.5), table.concat(ru, ", "))) end

print("")
print("+OVR = predicted rating gain from +" .. STEP ..
  " on that stat; stable = share of bootstrap fits agreeing.")
print("Note: this comes from comparing similar players, not from a")
print("controlled experiment. Treat it as a training priority, not a promise.")

local parts = {}
for k, id in ipairs(YOUTH) do
  parts[k] = ('"%d": "%s"'):format(id, advice[id]) end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
