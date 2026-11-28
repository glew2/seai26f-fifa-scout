-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- For each youngster (fifa1000.csv rows 8, 263, 311, 398, 433, 443, 466,
-- 477, 501, 899) we ask what happens to OVR+ if he improves one stat.
-- Method:
--   (1) find his K nearest players (ezr distx over the x columns, so
--       players of a similar type and position);
--   (2) fit a weighted ridge regression of OVR+ on all x stats over
--       those neighbours (standardized stats, closer neighbours weigh
--       more). Its slopes say how OVR+ moves, locally, per stat;
--   (3) for each stat, try a realistic improvement: +0.5 sd, but never
--       beyond the best value seen in the data (room to grow matters);
--   (4) advise the stat with the biggest predicted OVR+ gain.
-- The goals OVR+ and Age- are never candidates (age cannot be trained).
local ezr = require"ezr"

local FILE   = "../../../data/fifa1000.csv"
local KIDS   = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}
local K      = 150    -- neighbours in the local model
local STEP   = 0.5    -- improvement tried, in sd units
local LAMBDA = 0.05   -- ridge strength (fraction of total weight)

ezr.srand(ezr.the.seed)
local tbl  = ezr.Tbl(ezr.csv(FILE))
local rows = tbl.rows

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing OVR+ or Age- column")

-- candidate stats: numeric x columns
local xs = {}
for _, c in ipairs(tbl.cols.x) do
  if c.mu then xs[#xs + 1] = c end end
local P = #xs

-- per-column mean, sd, max (for standardizing and room to grow)
local mu, sd, hi = {}, {}, {}
for j, c in ipairs(xs) do
  mu[j], sd[j], hi[j] = c.mu, c:div() + 1e-9, -math.huge
  for _, r in ipairs(rows) do
    local v = r[c.at]
    if v ~= "?" and v > hi[j] then hi[j] = v end end end

local function z(r, j)
  local v = r[xs[j].at]
  if v == "?" then return 0 end
  return (v - mu[j]) / sd[j] end

-- Gaussian elimination with partial pivoting
local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p = i
    for k = i + 1, n do
      if math.abs(A[k][i]) > math.abs(A[p][i]) then p = k end end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local f = A[k][i] / piv
      if f ~= 0 then
        for m = i, n do A[k][m] = A[k][m] - f * A[i][m] end
        b[k] = b[k] - f * b[i] end end end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for m = i + 1, n do s = s - A[i][m] * x[m] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv end
  return x end

-- local weighted ridge regression around one row
local function localModel(me)
  local near = {}
  for _, r in ipairs(rows) do
    if r ~= me and r[ovr.at] ~= "?" then
      near[#near + 1] = {tbl:distx(me, r), r} end end
  near = ezr.keysort(near, function(p) return p[1] end)
  near = ezr.slice(near, 1, K)
  local dmax = near[#near][1] + 1e-9
  local ws, Z, Ys, sw = {}, {}, {}, 0
  for k, p in ipairs(near) do
    local u = p[1] / dmax
    local w = (1 - u * u * u) ^ 3 + 0.05     -- tricube, never zero
    ws[k], Ys[k], sw = w, p[2][ovr.at], sw + w
    local zr = {}
    for j = 1, P do zr[j] = z(p[2], j) end
    Z[k] = zr end
  local mz, my = {}, 0
  for j = 1, P do mz[j] = 0 end
  for k = 1, #near do
    my = my + ws[k] * Ys[k]
    for j = 1, P do mz[j] = mz[j] + ws[k] * Z[k][j] end end
  my = my / sw
  for j = 1, P do mz[j] = mz[j] / sw end
  local A, b = {}, {}
  for j = 1, P do
    A[j] = {}
    for m = 1, P do A[j][m] = (j == m) and LAMBDA * sw or 0 end
    b[j] = 0 end
  for k = 1, #near do
    local w, zr = ws[k], Z[k]
    local c = {}
    for j = 1, P do c[j] = zr[j] - mz[j] end
    local dy = Ys[k] - my
    for j = 1, P do
      local wc = w * c[j]
      b[j] = b[j] + wc * dy
      local Aj = A[j]
      for m = j, P do Aj[m] = Aj[m] + wc * c[m] end end end
  for j = 1, P do for m = 1, j - 1 do A[j][m] = A[m][j] end end
  local beta = solve(A, b)
  local pred = my
  for j = 1, P do pred = pred + beta[j] * (z(me, j) - mz[j]) end
  return beta, pred end

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #rows, ovr.mu, ovr:div(), age.mu, age:div()))
print(("method: local ridge model of OVR+ over %d nearest players; try +%.1f sd"):format(
  K, STEP))
print("        on each stat (capped at the best value seen); pick the biggest gain.")
print("")
print(("%5s %4s %4s %6s  %-20s %6s %6s %6s  %-20s %6s"):format(
  "row", "OVR", "Age", "model", "work on", "now", "to", "+OVR", "runner-up", "+OVR"))

local advice = {}
for _, id in ipairs(KIDS) do
  local me = rows[id + 1]
  assert(me, "no row " .. id)
  local beta, pred = localModel(me)
  local opts = {}
  for j, c in ipairs(xs) do
    local v = me[c.at]
    if v ~= "?" then
      local room = math.max(0, (hi[j] - v) / sd[j])
      local step = math.min(STEP, room)
      opts[#opts + 1] = {c=c, now=v, to=v + step * sd[j],
                         gain=beta[j] * step} end end
  opts = ezr.keysort(opts, function(o) return -o.gain end)
  local a, b = opts[1], opts[2]
  advice[#advice + 1] = {id=id, name=a.c.name}
  print(("%5d %4s %4s %6.1f  %-20s %6s %6.0f %6.2f  %-20s %6.2f"):format(
    id, ezr.show(me[ovr.at]), ezr.show(me[age.at]), pred,
    a.c.name, ezr.show(a.now), math.min(a.to, 1e9), a.gain,
    b and b.c.name or "-", b and b.gain or 0)) end

print("")
print("Note: model = local model's OVR+ for the player as he is now;")
print("      +OVR = predicted rating gain from the suggested improvement.")

local parts = {}
for _, a in ipairs(advice) do
  parts[#parts + 1] = ('"%d": "%s"'):format(a.id, a.name) end
print('{"advice": {' .. table.concat(parts, ", ") .. '}}')
