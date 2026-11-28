-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
--
-- Method: a local "what-if" model for each youngster.
--   1. Find the K players most similar to him (ezr's distx over the x
--      columns; the goals OVR+ and Age- are not used). Similar players
--      usually play the same role, so their OVR comes from the same
--      stats, e.g. GK stats for keepers and Finishing for strikers.
--   2. On those neighbours, fit a ridge regression of OVR+ on the
--      individual attributes. The summary stats PAC..PHY are left out
--      because they are built from the individual attributes and would
--      blur the credit.
--   3. For every trainable attribute (0..99 scale; not Weak foot or
--      Skill moves), raise it by STEP points, capped at 99. Then predict
--      the OVR gain: gain = slope * (new - old). The stat with the
--      biggest gain is the advice. Room to grow matters, so a stat
--      already near 99 gains little.

local ezr = require"ezr"

local FILE   = "../../../data/fifa1000.csv"
local KIDS   = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local K      = 150    -- neighbours in each local model
local STEP   = 10     -- training improvement tried per stat
local LAMBDA = 0.05   -- ridge strength, as a fraction of K

-- load --------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(FILE) do
  if header then rows[#rows + 1] = r else header = r end end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end
rows = tbl.rows

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

local SUMMARY = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true}
local NOTRAIN = {["Weak foot"]=true, ["Skill moves"]=true}

local preds, cands = {}, {}
for _, c in ipairs(tbl.cols.x) do
  if not SUMMARY[c.name] then
    preds[#preds + 1] = c
    if not NOTRAIN[c.name] then cands[c] = true end end end

local function num(v, c)
  return type(v) == "number" and v or c:mid() end

-- solve A x = b (Gaussian elimination, partial pivoting) -------------
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p = i
    for r = i + 1, n do
      if math.abs(A[r][i]) > math.abs(A[p][i]) then p = r end end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = i + 1, n do
      local f = A[r][i] / piv
      if f ~= 0 then
        for c = i, n do A[r][c] = A[r][c] - f * A[i][c] end
        b[r] = b[r] - f * b[i] end end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for c = i + 1, n do s = s - A[i][c] * x[c] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv end
  return x end

-- local ridge regression: slopes in raw units, per predictor ----------
local function localSlopes(kid)
  local ds = {}
  for _, r in ipairs(rows) do
    if r ~= kid and type(r[ovr.at]) == "number" then
      ds[#ds + 1] = {tbl:distx(kid, r), r} end end
  table.sort(ds, function(a, b) return a[1] < b[1] end)
  local nb = {}
  for j = 1, math.min(K, #ds) do nb[j] = ds[j][2] end
  local n, p = #nb, #preds

  local mu, sd = {}, {}
  for j, c in ipairs(preds) do
    local s, s2 = 0, 0
    for _, r in ipairs(nb) do
      local v = num(r[c.at], c); s = s + v; s2 = s2 + v * v end
    mu[j] = s / n
    sd[j] = math.sqrt(math.max(0, s2 / n - mu[j] ^ 2)) end
  local ymu = 0
  for _, r in ipairs(nb) do ymu = ymu + r[ovr.at] end
  ymu = ymu / n

  local Z = {}
  for i, r in ipairs(nb) do
    Z[i] = {}
    for j, c in ipairs(preds) do
      Z[i][j] = sd[j] > 1e-9 and (num(r[c.at], c) - mu[j]) / sd[j] or 0 end end

  local A, b = {}, {}
  for j = 1, p do
    A[j] = {}
    for k = 1, p do
      local s = 0
      for i = 1, n do s = s + Z[i][j] * Z[i][k] end
      A[j][k] = s end
    A[j][j] = A[j][j] + LAMBDA * n
    local s = 0
    for i = 1, n do s = s + Z[i][j] * (nb[i][ovr.at] - ymu) end
    b[j] = s end
  local beta = solve(A, b)

  -- local fit quality (mean abs error on neighbours)
  local err = 0
  for i = 1, n do
    local yhat = ymu
    for j = 1, p do yhat = yhat + beta[j] * Z[i][j] end
    err = err + math.abs(yhat - nb[i][ovr.at]) end

  local slope = {}
  for j = 1, p do
    slope[j] = sd[j] > 1e-9 and beta[j] / sd[j] or 0 end
  return slope, err / n, nb end

-- advise each youngster ---------------------------------------------
print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #rows, ovr:mid(), ovr:div(), age:mid(), age:div()))
print(("model: ridge regression of OVR on %d stats, fit on the %d most"):format(
  #preds, K))
print(("similar players; each stat is tried at +%d points (capped at 99)."):format(
  STEP))
print("")
print(("%5s %4s %4s %6s  %-44s"):format(
  "row", "OVR", "Age", "fitErr", "best stats to train (predicted OVR gain)"))

local advice, order = {}, {}
for _, id in ipairs(KIDS) do
  local kid = rows[id + 1]
  local slope, err = localSlopes(kid)
  local gains = {}
  for j, c in ipairs(preds) do
    if cands[c] then
      local v = num(kid[c.at], c)
      local up = math.max(0, math.min(99, v + STEP) - v)
      gains[#gains + 1] = {name = c.name, g = slope[j] * up, v = v} end end
  table.sort(gains, function(a, b)
    if a.g == b.g then return a.name < b.name end
    return a.g > b.g end)
  local txt = {}
  for i = 1, 3 do
    txt[#txt + 1] = ("%s %d->+%.2f"):format(
      gains[i].name, math.floor(gains[i].v + 0.5), gains[i].g) end
  print(("%5d %4s %4s %6.2f  %s"):format(
    id, tostring(kid[ovr.at]), tostring(kid[age.at]), err,
    table.concat(txt, ", ")))
  advice[id] = gains[1].name
  order[#order + 1] = id
end

print("")
print("For each youngster, the first stat listed is the one whose")
print(("+%d points of training is predicted to lift his OVR the most,"):format(STEP))
print("judged by how OVR rises with that stat among players like him.")

local parts = {}
for _, id in ipairs(order) do
  parts[#parts + 1] = ('"%d": "%s"'):format(id, advice[id]) end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
