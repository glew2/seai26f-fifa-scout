-- step9.lua : "Spot a player whose stats look like a data entry error"
-- Strategy (no labels needed: errors live in the free columns):
--   1) Hard checks. A free cell that is not a number, a stat outside the
--      0..99 scale (or the range seen in scout1000), or a Weak foot /
--      Skill moves value that is not a whole number in 1..5 is an error.
--   2) Soft checks. Real players are internally consistent: face stats
--      summarise sub-attributes, similar players have similar profiles,
--      goalkeepers have high GK skills, and so on. For each suspect report
--      we find its 10 nearest players in scout1000 on standardized free
--      columns. The distance is robust: the 3 most different columns are
--      dropped, so one bad cell cannot hide the true look-alikes. Every
--      column is then predicted as the median of those neighbours.
--   3) Each column's residual is scaled by how well this works on normal
--      data. We measure that by running the same check on 200 scout1000
--      players against the rest. The largest scaled residual is the score.
--   4) A report is a suspect if it fails a hard check, or if its score is
--      above the 99th percentile of the normal players' scores. Up to 10
--      suspects are reported, most suspicious first.
local ezr = require"ezr"

local PATH  = "../../../data/scout1000.csv"
local SPATH = "../../../data/suspect_reports.csv"
local K     = 10
local DROP  = 3
local NCAL  = 200

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local function load(path)
  local src = ezr.csv(path)
  local header = src()
  local rows = {}
  for r in src do rows[#rows+1] = r end
  local at = {}
  for j, name in ipairs(header) do at[name] = j end
  return header, rows, at
end

local header, rows, at    = load(PATH)
local sheader, srows, sat = load(SPATH)

local cols = {}                       -- free column names
for _, name in ipairs(header) do
  if not name:find"[+-]$" then cols[#cols+1] = name end
end
local NC = #cols

---------------------------------------------------------------- column stats
local mu, sd, lo, hi, isInt = {}, {}, {}, {}, {}
for k, name in ipairs(cols) do
  local j, s, n = at[name], 0, 0
  lo[k], hi[k], isInt[k] = math.huge, -math.huge, true
  for _, r in ipairs(rows) do
    local v = r[j]
    if type(v) == "number" then
      s, n = s + v, n + 1
      lo[k], hi[k] = math.min(lo[k], v), math.max(hi[k], v)
      if v % 1 ~= 0 then isInt[k] = false end
    end
  end
  mu[k] = n > 0 and s / n or 0
  local v2 = 0
  for _, r in ipairs(rows) do
    local v = r[j]
    if type(v) == "number" then v2 = v2 + (v - mu[k])^2 end
  end
  sd[k] = math.sqrt(v2 / math.max(1, n - 1))
  if sd[k] < 1e-9 then sd[k] = 1 end
end

local function rawOf(r, a)
  local raw = {}
  for k, name in ipairs(cols) do
    local j = a[name]
    raw[k] = j and r[j] or "?"
  end
  return raw
end
local function zOf(raw)
  local z = {}
  for k = 1, NC do
    if type(raw[k]) == "number" then z[k] = (raw[k] - mu[k]) / sd[k] end
  end
  return z
end

local RAW, Z = {}, {}
for i, r in ipairs(rows) do RAW[i] = rawOf(r, at); Z[i] = zOf(RAW[i]) end

---------------------------------------------------------------- neighbours
local function neighbors(zq, exclude)
  local best = {}                     -- sorted list of {d=, i=}, size <= K
  for i = 1, #rows do
    if i ~= exclude then
      local zi = Z[i]
      local s, n, t1, t2, t3 = 0, 0, 0, 0, 0
      for k = 1, NC do
        local a, b = zq[k], zi[k]
        if a and b then
          local d = (a - b) * (a - b)
          s, n = s + d, n + 1
          if d > t1 then t1, t2, t3 = d, t1, t2
          elseif d > t2 then t2, t3 = d, t2
          elseif d > t3 then t3 = d end
        end
      end
      if n > DROP then
        local d = (s - t1 - t2 - t3) / (n - DROP)
        if #best < K or d < best[#best].d then
          local p = #best + 1
          if p > K then p = K end
          best[p] = {d = d, i = i}
          while p > 1 and best[p].d < best[p-1].d do
            best[p], best[p-1] = best[p-1], best[p]; p = p - 1
          end
        end
      end
    end
  end
  return best
end

local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n == 0 then return nil end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2
end

-- residuals of every column vs neighbour medians
local function residuals(raw, zq, exclude)
  local nb = neighbors(zq, exclude)
  local out = {}
  for k = 1, NC do
    if type(raw[k]) == "number" then
      local vs = {}
      for _, p in ipairs(nb) do
        local v = RAW[p.i][k]
        if type(v) == "number" then vs[#vs+1] = v end
      end
      local m = median(vs)
      if m then out[k] = {pred = m, res = raw[k] - m} end
    end
  end
  return out
end

---------------------------------------------------------------- calibrate
local calIdx = {}
for i = 1, #rows do calIdx[i] = i end
calIdx = ezr.some(calIdx, NCAL)
local absRes, calRes = {}, {}
for k = 1, NC do absRes[k] = {} end
for c, i in ipairs(calIdx) do
  local res = residuals(RAW[i], Z[i], i)
  calRes[c] = res
  for k = 1, NC do
    if res[k] then table.insert(absRes[k], math.abs(res[k].res)) end
  end
end
local scale = {}
for k = 1, NC do
  local m = median(absRes[k]) or sd[k]
  scale[k] = math.max(1.0, 1.4826 * m)
end

local function softScore(res)
  local bestZ, bestK = 0, nil
  for k = 1, NC do
    if res[k] then
      local z = math.abs(res[k].res) / scale[k]
      if z > bestZ then bestZ, bestK = z, k end
    end
  end
  return bestZ, bestK
end

local calScores = {}
for c = 1, #calRes do calScores[c] = (softScore(calRes[c])) end
calScores = ezr.sorted(calScores)
local CUT = calScores[math.max(1, math.floor(0.99 * #calScores))]
print(("calibration on %d normal scout1000 players: 99th pct score = %.2f")
      :format(#calScores, CUT))

---------------------------------------------------------------- hard checks
local function hardCheck(raw)
  local why = {}
  for k, name in ipairs(cols) do
    local v = raw[k]
    if type(v) ~= "number" then
      if v ~= "?" then why[#why+1] = ("%s='%s' not a number"):format(name, tostring(v)) end
    elseif name == "Weak foot" or name == "Skill moves" then
      if v < 1 or v > 5 or v % 1 ~= 0 then
        why[#why+1] = ("%s=%s not 1..5"):format(name, ezr.show(v)) end
    else
      local a, b = math.min(0, lo[k]), math.max(99, hi[k])
      if v < a or v > b then
        why[#why+1] = ("%s=%s off the 0..99 scale"):format(name, ezr.show(v))
      elseif isInt[k] and v % 1 ~= 0 then
        why[#why+1] = ("%s=%s not a whole number"):format(name, ezr.show(v))
      end
    end
  end
  return why
end

---------------------------------------------------------------- examine reports
local reports = {}
for s, r in ipairs(srows) do
  local raw = rawOf(r, sat)
  local why = hardCheck(raw)
  -- hard-failed cells are left out of the neighbour search
  local clean = {}
  for k = 1, NC do clean[k] = raw[k] end
  for k, name in ipairs(cols) do
    local v = raw[k]
    if type(v) == "number" and (v < math.min(0, lo[k]) or v > math.max(99, hi[k])) then
      clean[k] = "?" end
  end
  local res = residuals(clean, zOf(clean), nil)
  local z, k = softScore(res)
  local score = z + (#why > 0 and 1000 * #why or 0)
  reports[#reports+1] = {row = s - 1, score = score, z = z, k = k,
                         res = res, raw = raw, why = why}
end

table.sort(reports, function(a, b)
  if a.score ~= b.score then return a.score > b.score end
  return a.row < b.row end)

print(("\nchecked %d reports. Most suspicious:"):format(#reports))
print(("%4s %8s  %-20s %7s %7s  %s"):format("row", "score", "worst column",
      "value", "typical", "notes"))
for j = 1, math.min(15, #reports) do
  local p = reports[j]
  local name, val, pred = "-", "-", "-"
  if p.k then
    name = cols[p.k]
    val  = ezr.show(p.raw[p.k])
    pred = ezr.show(p.res[p.k].pred)
  end
  local note = #p.why > 0 and table.concat(p.why, "; ")
               or (p.z > CUT and "inconsistent with look-alikes" or "")
  print(("%4d %8.2f  %-20s %7s %7s  %s"):format(p.row, p.z, name, val, pred, note))
end

local suspects = {}
for _, p in ipairs(reports) do
  if #suspects >= 10 then break end
  if #p.why > 0 or p.z > CUT then suspects[#suspects+1] = p.row end
end
if #suspects == 0 and reports[1] then suspects[1] = reports[1].row end

print(("\nsuspects (hard error, or score > %.2f): %d"):format(CUT, #suspects))
print("(score = biggest gap between a stat and what its 10 nearest look-alikes"
   .. " suggest, in units of normal gaps.)")

local strs = {}
for _, r in ipairs(suspects) do strs[#strs+1] = tostring(r) end
print('{"suspects": [' .. table.concat(strs, ", ") .. ']}')
