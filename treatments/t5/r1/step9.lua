-- step9.lua: "Spot a player whose stats look like a data entry error"
-- Plan (no labels needed: errors live in the FREE columns, so 0 of 50 spent):
--   1. Learn what consistent stats look like from the 1,000-player pool.
--   2. For every cell of every suspect report, ask three questions:
--        a. HARD checks: is the cell non-numeric, outside the range ever seen
--           in the pool (e.g. 0..99, Skill moves 1..5), or fractional where the
--           pool only has whole numbers?
--        b. RIDGE check: predict the cell from the report's other 41 stats
--           (one ridge per column, fitted on the pool). Score the gap in
--           robust sd units of the pool's own residuals.
--        c. kNN check: compare the cell with the same stat of the 10 most
--           similar pool players (ezr distx). This handles keepers and
--           outfielders, which the linear model mixes up.
--      Soft score of a cell = min(ridge z, kNN z). Both views must agree
--      that the value is out of place.
--      Cell score = max(hard score, soft score).
--   3. Row score = its worst cell. Report the most suspicious rows.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local SPATH  = "../../../data/suspect_reports.csv"
local K      = 10        -- neighbours for the kNN check
local LAM    = 10        -- ridge penalty (Gram diagonal is ~1000)
local THRESH = 4         -- min row score to be called a suspect
local MAXOUT = 10

ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(PATH))
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local xs = tbl.cols.x
local D  = #xs

-- clean the pool: impute any missing x cell with its column mean
for _, r in ipairs(tbl.rows) do
  for _, c in ipairs(xs) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end
local P = #tbl.rows

--------------------------------------------------------------------------
-- pool statistics per x column
--------------------------------------------------------------------------
local mu, sd, lo, hi, allInt = {}, {}, {}, {}, {}
for k, c in ipairs(xs) do
  local num = ezr.Num()
  lo[k], hi[k], allInt[k] = math.huge, -math.huge, true
  for _, r in ipairs(tbl.rows) do
    local v = r[c.at]
    num:add(v)
    if v < lo[k] then lo[k] = v end
    if v > hi[k] then hi[k] = v end
    if v % 1 ~= 0 then allInt[k] = false end
  end
  mu[k], sd[k] = num.mu, num:div() + 1e-9
end

local function zrow(r)
  local z = {}
  for k, c in ipairs(xs) do z[k] = (r[c.at] - mu[k]) / sd[k] end
  return z
end
local Z = {}
for i, r in ipairs(tbl.rows) do Z[i] = zrow(r) end

--------------------------------------------------------------------------
-- ridge per column, built from one shared Gram matrix
--------------------------------------------------------------------------
local G = {}
for a = 1, D do G[a] = {}; for b = 1, D do G[a][b] = 0 end end
for i = 1, P do
  local z = Z[i]
  for a = 1, D do
    local za, Ga = z[a], G[a]
    for b = a, D do Ga[b] = Ga[b] + za * z[b] end
  end
end
for a = 1, D do for b = 1, a - 1 do G[a][b] = G[b][a] end end

local function solve(A, b)
  local n = #b
  for i = 1, n do
    local p, pv = i, math.abs(A[i][i])
    for k = i + 1, n do
      if math.abs(A[k][i]) > pv then p, pv = k, math.abs(A[k][i]) end
    end
    A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    for k = i + 1, n do
      local m = A[k][i] / piv
      if m ~= 0 then
        local Ak, Ai = A[k], A[i]
        for j = i, n do Ak[j] = Ak[j] - m * Ai[j] end
        b[k] = b[k] - m * b[i]
      end
    end
  end
  local x = {}
  for i = n, 1, -1 do
    local s = b[i]
    for j = i + 1, n do s = s - A[i][j] * x[j] end
    local piv = A[i][i]
    if math.abs(piv) < 1e-12 then piv = 1e-12 end
    x[i] = s / piv
  end
  return x
end

local models = {}
for j = 1, D do
  local o = {}
  for k = 1, D do if k ~= j then o[#o+1] = k end end
  local A, b = {}, {}
  for p = 1, #o do
    A[p] = {}
    for q = 1, #o do A[p][q] = G[o[p]][o[q]] end
    A[p][p] = A[p][p] + LAM
    b[p] = G[o[p]][j]
  end
  models[j] = {o = o, w = solve(A, b)}
end

local function ridgePred(j, z)
  local m, s = models[j], 0
  for p, k in ipairs(m.o) do s = s + m.w[p] * z[k] end
  return mu[j] + sd[j] * s
end

local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n % 2 == 1 then return s[(n + 1) / 2] end
  return (s[n / 2] + s[n / 2 + 1]) / 2
end
local function mad(t, m)
  local d = {}
  for i, v in ipairs(t) do d[i] = math.abs(v - m) end
  return 1.4826 * median(d)
end

-- robust residual scale per column, from the pool itself
local rscale = {}
for j, c in ipairs(xs) do
  local res = {}
  for i, r in ipairs(tbl.rows) do res[i] = r[c.at] - ridgePred(j, Z[i]) end
  rscale[j] = math.max(0.5, mad(res, median(res)))
end

--------------------------------------------------------------------------
-- read the suspect reports
--------------------------------------------------------------------------
local reports, header = {}, nil
for srow in ezr.csv(SPATH) do
  if not header then header = srow
  else
    local r = {}
    for j, name in ipairs(header) do
      if at[name] then r[at[name]] = srow[j] end
    end
    reports[#reports+1] = r
  end
end
print(("pool %d players; %d suspect reports to check (labels spent %d: none needed)")
      :format(P, #reports, oracle.spent()))

--------------------------------------------------------------------------
-- score every report
--------------------------------------------------------------------------
local results = {}
for s, raw in ipairs(reports) do
  local clean, hard, why = {}, {}, {}
  for y, _ in pairs({}) do end
  for _, yc in ipairs(tbl.cols.y) do clean[yc.at] = "?" end
  for k, c in ipairs(xs) do
    local v = raw[c.at]
    hard[k] = 0
    if v == nil or v == "?" or v == "" then
      clean[c.at] = mu[k]                       -- missing: not an error per se
    elseif type(v) ~= "number" then
      hard[k], why[k] = 20, "not a number"
      clean[c.at] = mu[k]
    else
      local bad = false
      if v < lo[k] or v > hi[k] then
        local ex = v < lo[k] and (lo[k] - v) or (v - hi[k])
        hard[k] = 6 + 3 * ex / sd[k]
        if v < 0 or v > 99 then hard[k] = hard[k] + 10 end
        why[k] = ("outside pool range %s..%s"):format(ezr.show(lo[k]), ezr.show(hi[k]))
        bad = true
      end
      if allInt[k] and v % 1 ~= 0 then
        hard[k] = math.max(hard[k], 5)
        why[k] = why[k] or "fractional where pool is whole numbers"
      end
      clean[c.at] = bad and mu[k] or v
    end
  end

  local z = zrow(clean)
  -- nearest pool players
  local nb = {}
  for i, r in ipairs(tbl.rows) do nb[i] = {tbl:distx(clean, r), r} end
  table.sort(nb, function(a, b) return a[1] < b[1] end)

  local best = {score = -1}
  for k, c in ipairs(xs) do
    local v = raw[c.at]
    local cell, zr, zk, expect = hard[k], 0, 0, nil
    if type(v) == "number" then
      local pr = ridgePred(k, z)
      zr = math.abs(v - pr) / rscale[k]
      local vals = {}
      for q = 1, K do vals[q] = nb[q][2][c.at] end
      local m = median(vals)
      local sc = math.max(1, 0.5 * rscale[k], mad(vals, m))
      zk = math.abs(v - m) / sc
      expect = (pr + m) / 2
      cell = math.max(cell, math.min(zr, zk))
    end
    if cell > best.score then
      best = {score = cell, col = c.name, v = v, zr = zr, zk = zk,
              expect = expect, why = why[k] or "inconsistent with other stats"}
    end
  end
  best.row = s - 1
  results[#results+1] = best
end

table.sort(results, function(a, b)
  if a.score ~= b.score then return a.score > b.score end
  return a.row < b.row end)

--------------------------------------------------------------------------
-- report
--------------------------------------------------------------------------
print("\nmost suspicious reports (score = worst cell; >= " .. THRESH .. " counts as suspect):")
print(("%4s %5s %7s  %-20s %7s %8s %6s %6s  %s")
      :format("rank", "row", "score", "column", "value", "expected", "zRidge", "zKnn", "reason"))
for q = 1, math.min(15, #results) do
  local b = results[q]
  print(("%4d %5d %7.2f  %-20s %7s %8s %6.1f %6.1f  %s"):format(
    q, b.row, b.score, b.col, tostring(b.v),
    b.expect and ("%.1f"):format(b.expect) or "-", b.zr, b.zk, b.why))
end

local suspects = {}
for _, b in ipairs(results) do
  if #suspects >= MAXOUT then break end
  if b.score >= THRESH then suspects[#suspects+1] = b.row end
end
if #suspects == 0 and #results > 0 then suspects[1] = results[1].row end

local sc = {}
for i, b in ipairs(results) do sc[i] = b.score end
print(("\nrow scores: median %.2f, max %.2f; %d reports flagged as suspect")
      :format(median(sc), sc[1] or 0, #suspects))
print(("labels spent %d of 50"):format(oracle.spent()))

local out = {}
for _, r in ipairs(suspects) do out[#out+1] = tostring(r) end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
