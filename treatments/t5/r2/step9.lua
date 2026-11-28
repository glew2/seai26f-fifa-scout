-- step9.lua: "Spot a player whose stats look like a data entry error"
-- A data entry error breaks the usual links between a player's stats.
-- For example, the face stats (PAC..PHY) come from the detailed
-- attributes, and similar players have similar numbers. So each cell of
-- a new report is checked against what its look-alikes say it should be.
-- 1. Learn what "normal" looks like from the free columns of all 1,000
--    scout1000 players. No labels are needed, because the goals play no
--    part in the error check (and suspect reports cannot be labelled).
-- 2. Leave-one-column-out kNN. For each report and each free column j:
--      - find the k nearest scout1000 players, using every free column
--        except j. Columns are standardised, and each column's squared
--        gap is clipped, so one wild cell cannot hijack the distance;
--      - expected value of j = median of those neighbours' j values;
--      - surprise = |actual - expected| / (robust residual scale of j).
-- 3. The residual scale of each column, and the alarm threshold, come
--    from running the same check on 300 scout1000 players (leaving
--    each one out of its own neighbour search).
-- 4. Non-numeric cells are flagged outright; missing "?" cells are mild.
--    Row score = its most surprising cell. Reports above the 99th
--    percentile of normal players are suspects, most suspicious first.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE    = "../../../data/scout1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local K       = 10     -- neighbours
local CLIP    = 9      -- max squared z-gap per column in distances
local NCAL    = 300    -- calibration players
local MAXOUT  = 10

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local function load(file)
  local src, rows = ezr.csv(file), {}
  local header = src()
  for r in src do rows[#rows+1] = r end
  return header, rows
end
local header, rows = load(FILE)
local sheader, srows = load(SUSPECT)
print(("loaded %d reference players, %d suspect reports"):format(#rows, #srows))

local free = {}
for j, name in ipairs(header) do
  if not tostring(name):find"[+-]$" then free[#free+1] = {at = j, name = name} end
end
local sat = {}
for j, name in ipairs(sheader) do sat[name] = j end
for _, c in ipairs(free) do c.sat = sat[c.name] or c.at end
local NC = #free

---------------------------------------------------------------- standardise
for _, c in ipairs(free) do
  local n, s, s2 = 0, 0, 0
  for _, r in ipairs(rows) do
    local v = r[c.at]
    if type(v) == "number" then n, s, s2 = n + 1, s + v, s2 + v * v end
  end
  c.mu = n > 0 and s / n or 0
  c.sd = n > 1 and math.sqrt(math.max(s2 / n - c.mu ^ 2, 0)) or 1
  if c.sd < 1e-6 then c.sd = 1 end
end

-- z vector: false where the cell is not a number
local function zvec(r, useS)
  local z = {}
  for d, c in ipairs(free) do
    local v = r[useS and c.sat or c.at]
    z[d] = type(v) == "number" and (v - c.mu) / c.sd or false
  end
  return z
end
local Z = {}
for i, r in ipairs(rows) do
  local z = zvec(r)
  for d = 1, NC do if z[d] == false then z[d] = 0 end end
  Z[i] = z
end
local N = #Z

---------------------------------------------------------------- leave-one-column-out kNN
local function predict(qz, selfI)
  local D2 = {}
  for i = 1, N do
    if i ~= selfI then
      local zi, s = Z[i], 0
      for d = 1, NC do
        local q = qz[d]
        if q then
          local x = q - zi[d]; x = x * x
          if x > CLIP then x = CLIP end
          s = s + x
        end
      end
      D2[i] = s
    end
  end
  local pred = {}
  for j = 1, NC do
    local bd, bi, n = {}, {}, 0
    local qj = qz[j]
    for i = 1, N do
      if i ~= selfI then
        local d = D2[i]
        if qj then
          local x = qj - Z[i][j]; x = x * x
          if x > CLIP then x = CLIP end
          d = d - x
        end
        if n < K or d < bd[n] then
          local pos
          if n < K then n = n + 1; pos = n else pos = K end
          while pos > 1 and bd[pos - 1] > d do
            bd[pos], bi[pos] = bd[pos - 1], bi[pos - 1]; pos = pos - 1
          end
          bd[pos], bi[pos] = d, i
        end
      end
    end
    local vs = {}
    for m = 1, n do vs[m] = Z[bi[m]][j] end
    table.sort(vs)
    local h = math.floor(n / 2)
    pred[j] = (n % 2 == 1) and vs[h + 1] or (vs[h] + vs[h + 1]) / 2
  end
  return pred
end

---------------------------------------------------------------- calibrate on normal players
local idx = {}
for i = 1, N do idx[i] = i end
local cal = ezr.some(idx, NCAL)
local res = {}
for j = 1, NC do res[j] = {} end
local calPred = {}
for m, i in ipairs(cal) do
  local p = predict(Z[i], i)
  calPred[m] = p
  for j = 1, NC do res[j][m] = math.abs(Z[i][j] - p[j]) end
end
for j, c in ipairs(free) do
  local s = ezr.sorted(res[j])
  c.scale = math.max(0.25, 1.4826 * s[math.floor(#s / 2) + 1])
end
local calMax = {}
for m, i in ipairs(cal) do
  local mx = 0
  for j, c in ipairs(free) do
    mx = math.max(mx, math.abs(Z[i][j] - calPred[m][j]) / c.scale)
  end
  calMax[m] = mx
end
calMax = ezr.sorted(calMax)
local THRESH = calMax[math.max(1, math.floor(0.99 * #calMax))]
print(("calibrated on %d normal players: 99th percentile of worst-cell surprise = %.2f")
  :format(#cal, THRESH))

---------------------------------------------------------------- check the reports
local report = {}
for s, r in ipairs(srows) do
  local qz = zvec(r, true)
  local p = predict(qz, nil)
  local cells = {}
  for j, c in ipairs(free) do
    local v = r[c.sat]
    local sc, why
    if type(v) == "number" then
      sc = math.abs(qz[j] - p[j]) / c.scale
      why = "number"
    elseif v == "?" then
      sc, why = 3, "missing"
    else
      sc, why = 1000, "not a number"
    end
    cells[#cells+1] = {name = c.name, v = v, exp = p[j] * c.sd + c.mu,
                       score = sc, why = why}
  end
  cells = ezr.keysort(cells, function(x) return -x.score end)
  report[#report+1] = {row = s - 1, score = cells[1].score, cells = cells}
end
report = ezr.keysort(report, function(x) return -x.score end)

local suspects = {}
for _, x in ipairs(report) do
  if #suspects < MAXOUT and x.score > THRESH then suspects[#suspects+1] = x end
end
if #suspects == 0 then suspects[1] = report[1] end

print(("\n%d of %d reports look like data entry errors (worst-cell surprise > %.2f):")
  :format(#suspects, #srows, THRESH))
print(("%4s %5s %8s   %-20s %10s %10s"):format("rank", "row", "score", "column", "value", "expected"))
for k, x in ipairs(suspects) do
  for m = 1, 2 do
    local c = x.cells[m]
    if m == 1 or c.score > THRESH then
      print(("%4s %5s %8s   %-20s %10s %10.1f%s"):format(
        m == 1 and tostring(k) or "", m == 1 and tostring(x.row) or "",
        m == 1 and ("%.1f"):format(x.score) or "",
        c.name, tostring(c.v), c.exp, c.why ~= "number" and ("  (" .. c.why .. ")") or ""))
    end
  end
end

print("\nnext most surprising reports (below the alarm):")
local shown = 0
for _, x in ipairs(report) do
  if x.score <= THRESH and shown < 3 then
    shown = shown + 1
    print(("  row %d  score %.1f  (%s)"):format(x.row, x.score, x.cells[1].name))
  end
end
print(("total labels spent: %d of 50 (no labels needed: errors show in the free columns)")
  :format(oracle.spent()))

local out = {}
for k, x in ipairs(suspects) do out[k] = tostring(x.row) end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
