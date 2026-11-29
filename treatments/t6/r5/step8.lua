-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- Earlier steps are scripts, not modules: requiring them would rerun them
-- and spend budget. So, like step2, this file calls ezr directly.
-- 1. Label OVR+ for the 10 youngsters, then for 40 random players.
-- 2. Fit a ridge regression on all standardized free columns. This is
--    step2's method, using every column instead of just the top 5.
-- 3. For each youngster, try raising each stat by one sd, capped at the
--    best value seen in scout1000. Advise the stat whose raise gives the
--    biggest predicted OVR+ gain.
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local BUDGET, LAMBDA = 50, 10
local KIDS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

-- 1. labels: the youngsters first, then a random spread
local X, Y, seen = {}, {}, {}
local function buy(j)
  if seen[j] or oracle.spent() >= BUDGET then return end
  seen[j] = true
  X[#X+1] = tbl.rows[j + 1]
  Y[#Y+1] = oracle.label(j)["OVR+"] end
for _, j in ipairs(KIDS) do buy(j) end
local ids = {}
for j = 1, #tbl.rows do ids[j] = j - 1 end
for _, j in ipairs(ezr.shuffle(ids)) do buy(j) end
local truth = {}
for k, r in ipairs(X) do truth[r] = Y[k] end

-- 2. ridge regression on all free columns (as in step2)
local feats = tbl.cols.x
local function row2v(r)
  local v = {1}
  for _, c in ipairs(feats) do
    v[#v+1] = (r[c.at] - c.mu) / (c:div() + 1e-32) end
  return v end
local n = #feats + 1
local A, b = {}, {}
for p = 1, n do A[p] = {}; b[p] = 0
  for q = 1, n do A[p][q] = (p == q and p > 1) and LAMBDA or 0 end end
for k, r in ipairs(X) do
  local v = row2v(r)
  for p = 1, n do
    b[p] = b[p] + v[p] * Y[k]
    for q = 1, n do A[p][q] = A[p][q] + v[p] * v[q] end end end
for p = 1, n do                                    -- gauss-jordan
  local piv = p
  for q = p + 1, n do
    if math.abs(A[q][p]) > math.abs(A[piv][p]) then piv = q end end
  A[p], A[piv], b[p], b[piv] = A[piv], A[p], b[piv], b[p]
  for q = 1, n do
    if q ~= p then
      local m = A[q][p] / A[p][p]
      for s = p, n do A[q][s] = A[q][s] - m * A[p][s] end
      b[q] = b[q] - m * b[p] end end end
local w = {}
for p = 1, n do w[p] = b[p] / A[p][p] end
local function predict(r)
  local v, y = row2v(r), 0
  for p = 1, n do y = y + w[p] * v[p] end
  return y end

local err = 0
for k, r in ipairs(X) do err = err + math.abs(predict(r) - Y[k]) end

-- 3. what-if: raise each stat by one sd, capped at the column's best value
local top = {}
for _, c in ipairs(feats) do
  top[c] = -math.huge
  for _, r in ipairs(tbl.rows) do top[c] = math.max(top[c], r[c.at]) end end

print(("labels spent: %d"):format(oracle.spent()))
print(("ridge on %d columns, train MAE: %.2f"):format(#feats, err / #X))
print("  row  OVR+  pred  work on             now -> target  gain")
local json = {}
for _, j in ipairs(KIDS) do
  local r = tbl.rows[j + 1]
  local best
  for p, c in ipairs(feats) do
    local sd   = c:div() + 1e-32
    local step = math.min(sd, top[c] - r[c.at])
    local gain = w[p + 1] * step / sd
    if step > 0 and (not best or gain > best.gain) then
      best = {c = c, gain = gain, to = r[c.at] + step} end end
  print(("%5d %5s %5.1f  %-18s %5s -> %-6s %+5.2f"):format(
        j, tostring(truth[r]), predict(r), best.c.name,
        tostring(ezr.round(r[best.c.at])), tostring(ezr.round(best.to)),
        best.gain))
  json[#json+1] = ('"%d": "%s"'):format(j, best.c.name) end
print('{"advice": {' .. table.concat(json, ", ") .. '}}')
