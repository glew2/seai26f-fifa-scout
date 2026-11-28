-- step4.lua: "As new scouting reports come in one at a time, tell me right
-- away if each player is worth a closer look"
-- "Worth a look" means close to heaven on both goals: high OVR+ and low Age-.
-- The distance to heaven is d2h, where 0 is best.
-- 1. Spend the 50 labels on scout1000.csv:
--    - 30 labels go to ezr's acquirer, which hunts for good players;
--    - 20 labels go to diverse players, picked farthest-first, so the
--      model also sees the rest of the space.
-- 2. Learn d2h from the free columns with three model families:
--    kNN over ezr's distx, ezr regression trees, and ridge regression.
--    Leave-one-out error picks one model, or the average of two.
-- 3. Stream the reports in file order. Each report gets a predicted d2h,
--    which joins a pool of the predicted d2h of all scout1000 players
--    plus the reports seen so far. A report is flagged at once if it
--    falls in the best TOP fraction of that pool.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local BUDGET = 50
local FOCUS  = 30      -- labels spent by the acquirer
local TOP    = 0.15    -- flag reports in the best 15% of the pool

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local tbl    = ezr.Tbl{header}
local rowNo, n = {}, -1
for row in src do n = n + 1; rowNo[row] = n; tbl:add(row) end
tbl.model = oracle.model
print(("loaded %d players, %d free columns"):format(#tbl.rows, #tbl.cols.x))

local at = {}
for j, name in ipairs(header) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

---------------------------------------------------------------- 1. labels
local lab  = tbl:acquirer(FOCUS)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
print(("acquirer labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

-- spend the rest of the budget farthest-first, for diversity
while oracle.spent() < BUDGET do
  local unl = {}
  for _, r in ipairs(tbl.rows) do if not seen[r] then unl[#unl+1] = r end end
  if #unl == 0 then break end
  local best, bd = nil, -1
  for _, r in ipairs(ezr.some(unl, 200)) do
    local m = math.huge
    for _, l in ipairs(lab) do m = math.min(m, tbl:distx(r, l)) end
    if m > bd then best, bd = r, m end
  end
  tbl:disty(best)   -- this call buys the label
  seen[best] = true
  lab[#lab+1] = best
end
print(("labelled %d players in total (spent=%d of %d)"):format(
  #lab, oracle.spent(), BUDGET))

-- compute d2h only after all labels are in, so every label uses the same scale
local Y = {}
for _, r in ipairs(lab) do Y[r] = tbl:disty(r) end

---------------------------------------------------------------- features for ridge
local MAIN = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local GK   = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local colmu = {}
for _, c in ipairs(tbl.cols.x) do colmu[c.at] = c.mu end
local function cell(r, j)
  local v = r[j]
  return type(v) == "number" and v or (colmu[j] or 0)
end
local function raw(r)
  local f, six = {}, {}
  for _, nm in ipairs(MAIN) do
    local v = cell(r, at[nm]); f[#f+1] = v; six[#six+1] = v
  end
  table.sort(six, function(a, b) return a > b end)
  f[#f+1] = six[1]
  f[#f+1] = (six[1] + six[2] + six[3]) / 3
  f[#f+1] = cell(r, at["Reactions"])
  f[#f+1] = cell(r, at["Composure"])
  f[#f+1] = cell(r, at["Ball Control"])
  local g = 0
  for _, nm in ipairs(GK) do g = g + cell(r, at[nm]) end
  f[#f+1] = g / #GK
  f[#f+1] = cell(r, at["Skill moves"])
  f[#f+1] = cell(r, at["Weak foot"])
  f[#f+1] = cell(r, at["Stamina"])
  f[#f+1] = cell(r, at["Sprint Speed"])
  return f
end

local D, fmu, fsd = 0, {}, {}
do
  local all = {}
  for i, r in ipairs(tbl.rows) do all[i] = raw(r) end
  D = #all[1]
  for d = 1, D do
    local s, s2 = 0, 0
    for _, f in ipairs(all) do s, s2 = s + f[d], s2 + f[d]^2 end
    fmu[d] = s / #all
    fsd[d] = math.sqrt(math.max(s2 / #all - fmu[d]^2, 0)) + 1e-9
  end
end
local fcache = setmetatable({}, {__mode = "k"})
local function feats(r)
  if fcache[r] then return fcache[r] end
  local f, z = raw(r), {}
  for d = 1, D do z[d] = (f[d] - fmu[d]) / fsd[d] end
  fcache[r] = z
  return z
end

---------------------------------------------------------------- 2. models
local function solve(A, b, m)
  for c = 1, m do
    local p = c
    for r = c+1, m do if math.abs(A[r][c]) > math.abs(A[p][c]) then p = r end end
    A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for r = c+1, m do
      local f = A[r][c] / piv
      if f ~= 0 then
        for k = c, m do A[r][k] = A[r][k] - f * A[c][k] end
        b[r] = b[r] - f * b[c]
      end
    end
  end
  local x = {}
  for c = m, 1, -1 do
    local s = b[c]
    for k = c+1, m do s = s - A[c][k] * x[k] end
    local piv = A[c][c]; if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[c] = s / piv
  end
  return x
end

local function ridge(train, lambda)
  local mx, my = {}, 0
  for d = 1, D do mx[d] = 0 end
  for _, r in ipairs(train) do
    local f = feats(r); my = my + Y[r]
    for d = 1, D do mx[d] = mx[d] + f[d] end
  end
  my = my / #train
  for d = 1, D do mx[d] = mx[d] / #train end
  local A, b = {}, {}
  for p = 1, D do
    A[p], b[p] = {}, 0
    for q = 1, D do A[p][q] = (p == q) and lambda or 0 end
  end
  for _, r in ipairs(train) do
    local f, x = feats(r), {}
    for d = 1, D do x[d] = f[d] - mx[d] end
    local yy = Y[r] - my
    for p = 1, D do
      b[p] = b[p] + x[p] * yy
      for q = 1, D do A[p][q] = A[p][q] + x[p] * x[q] end
    end
  end
  local w = solve(A, b, D)
  return function(r)
    local f, s = feats(r), my
    for d = 1, D do s = s + w[d] * (f[d] - mx[d]) end
    return s
  end
end

local function knn(train, k)
  return function(r)
    local t = {}
    for _, l in ipairs(train) do t[#t+1] = {tbl:distx(r, l), l} end
    table.sort(t, function(a, b) return a[1] < b[1] end)
    local sw, sy = 0, 0
    for j = 1, math.min(k, #t) do
      local w = 1 / (t[j][1] + 1e-3)
      sw, sy = sw + w, sy + w * Y[t[j][2]]
    end
    return sy / sw
  end
end

local function tree(train)
  local t = ezr.Tree(tbl, train, function(r) return Y[r] end)
  return function(r) return t:leaf(tbl, r) end
end

local cands = {}
for _, k in ipairs{3, 5, 8} do
  cands[#cands+1] = {name = "knn(k=" .. k .. ")",
                     make = function(tr) return knn(tr, k) end}
end
cands[#cands+1] = {name = "tree", make = tree}
for _, lam in ipairs{1, 10, 30} do
  cands[#cands+1] = {name = "ridge(l=" .. lam .. ")",
                     make = function(tr) return ridge(tr, lam) end}
end

local function loo(make)
  local err, preds = 0, {}
  for j, r in ipairs(lab) do
    local train = {}
    for jj, rr in ipairs(lab) do if jj ~= j then train[#train+1] = rr end end
    preds[j] = make(train)(r)
    err = err + math.abs(preds[j] - Y[r])
  end
  return err / #lab, preds
end

print("\nleave-one-out mean absolute error of predicted d2h:")
for _, c in ipairs(cands) do
  c.mae, c.preds = loo(c.make)
  print(("  %-12s %6.4f"):format(c.name, c.mae))
end
local pick, pickMae = {cands[1]}, cands[1].mae
for _, c in ipairs(cands) do
  if c.mae < pickMae then pick, pickMae = {c}, c.mae end
end
for a = 1, #cands do
  for b = a+1, #cands do
    local e = 0
    for j, r in ipairs(lab) do
      e = e + math.abs((cands[a].preds[j] + cands[b].preds[j]) / 2 - Y[r])
    end
    e = e / #lab
    if e < pickMae then pick, pickMae = {cands[a], cands[b]}, e end
  end
end
print(("chosen: %s   (LOO MAE %.4f)"):format(
  table.concat(ezr.map(pick, function(c) return c.name end), " + "), pickMae))

local fitted = {}
for j, c in ipairs(pick) do fitted[j] = c.make(lab) end
local function predict(r)
  local s = 0
  for _, f in ipairs(fitted) do s = s + f(r) end
  return s / #fitted
end

---------------------------------------------------------------- 3. stream
-- the pool starts with all scout1000 players: true d2h where labelled,
-- predicted d2h elsewhere
local pool = {}
for _, r in ipairs(tbl.rows) do pool[#pool+1] = Y[r] or predict(r) end
local function insert(t, v)   -- keep the pool sorted
  local lo, hi = 1, #t + 1
  while lo < hi do
    local mid = math.floor((lo + hi) / 2)
    if t[mid] < v then lo = mid + 1 else hi = mid end
  end
  table.insert(t, lo, v)
end
table.sort(pool)

local ssrc = ezr.csv(STREAM)
ssrc()   -- skip the header
local flagged, i = {}, -1
print(("\nstreaming reports (flag = predicted d2h in the best %d%% so far):")
  :format(math.floor(TOP * 100 + 0.5)))
print(("%5s %5s %5s %5s %5s %5s %5s %7s %7s  %s"):format(
  "row", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "d2h?", "cut", "decision"))
for r in ssrc do
  i = i + 1
  local p = predict(r)        -- uses free columns only; never asks the oracle
  insert(pool, p)
  local cut = pool[math.max(1, math.floor(TOP * #pool))]
  local yes = p <= cut
  if yes then flagged[#flagged+1] = i end
  if yes or i < 10 then
    print(("%5d %5s %5s %5s %5s %5s %5s %7.3f %7.3f  %s"):format(i,
      tostring(r[at.PAC]), tostring(r[at.SHO]), tostring(r[at.PAS]),
      tostring(r[at.DRI]), tostring(r[at.DEF]), tostring(r[at.PHY]),
      p, cut, yes and "LOOK CLOSER" or "pass"))
  end
end
print(("\n%d of %d reports flagged as worth a closer look"):format(#flagged, i + 1))
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
