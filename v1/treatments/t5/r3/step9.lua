-- step9.lua: "Spot a player whose stats look like a data entry error"
--
-- Method: check every cell of each new report against what the other
-- cells of that SAME report predict.
--   1. Range check: stats live on 1..99, Weak foot and Skill moves on
--      1..5, and Age on 15..45. A value outside its range is an error
--      for sure.
--   2. Consistency check (leave-one-column-out k-NN): for each column c
--      of a report, find the K known players most similar to it on all
--      the OTHER columns. Distances use ezr's per-column norm. Their
--      inverse-distance weighted mean of c is the expected value. A
--      typo shows up as a cell that is far from the value its own other
--      stats imply. Examples: PAC 17 with Acceleration 90, or a striker
--      with GK Diving 85.
--   3. Each residual is scaled by that column's typical leave-out
--      error. That error is measured the same way on a sample of known,
--      clean players. A report's suspicion score is its worst scaled
--      residual, plus a large bonus for every range violation.
--   4. Reports are flagged when their score beats every score seen on
--      the clean sample. They are listed most suspicious first, with
--      the worst cell named.

local ezr = require"ezr"

local TRAIN   = "../../../data/fifa1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local K       = 10     -- neighbours per leave-one-out guess
local NCAL    = 150    -- known players used to calibrate residual scales
local MAXOUT  = 10
local BONUS   = 100    -- score added per out-of-range cell

-- load ----------------------------------------------------------------
local function load(file)
  local header, rows = nil, {}
  for r in ezr.csv(file) do
    if header then rows[#rows + 1] = r else header = r end end
  return header, rows end

local header, known = load(TRAIN)
local tbl = ezr.Tbl({header})
for _, r in ipairs(known) do tbl:add(r) end
known = tbl.rows
local _, reports = load(SUSPECT)

local cols = tbl.cols.all
local M, N = #cols, #known

local function range(c)
  if c.name == "Weak foot" or c.name == "Skill moves" then return 1, 5 end
  if c.name == "Age-" then return 15, 45 end
  return 1, 99 end

local function isnum(v) return type(v) == "number" end

-- normalised known matrix (flat) --------------------------------------
local KN, KV = {}, {}
for i, r in ipairs(known) do
  for ci, c in ipairs(cols) do
    local v = r[c.at]
    local k = (i - 1) * M + ci
    if isnum(v) then KN[k] = c:norm(v); KV[k] = v
    else KN[k] = false; KV[k] = false end end end

-- leave-one-column-out residuals for one row --------------------------
local G, TOT, CNT = {}, {}, {}
local function residuals(row, skip)
  local nv = {}
  for ci, c in ipairs(cols) do
    local v = row[c.at]
    nv[ci] = isnum(v) and c:norm(v) or false end
  for i = 1, N do
    local tot, cnt, base = 0, 0, (i - 1) * M
    if i == skip then TOT[i] = false else
      for ci = 1, M do
        local a, b = nv[ci], KN[base + ci]
        if a and b then
          local g = (a - b) ^ 2
          G[base + ci] = g; tot = tot + g; cnt = cnt + 1
        else G[base + ci] = false end end
      TOT[i], CNT[i] = tot, cnt end end
  local res = {}
  for ci, c in ipairs(cols) do
    local v = row[c.at]
    if isnum(v) then
      local bd, bv, nb = {}, {}, 0
      for i = 1, N do
        if TOT[i] then
          local base = (i - 1) * M
          local kv = KV[base + ci]
          if kv then
            local g = G[base + ci]
            local cnt = CNT[i] - (g and 1 or 0)
            if cnt > 0 then
              local d = (TOT[i] - (g or 0)) / cnt
              if nb < K or d < bd[nb] then
                local j = nb < K and nb + 1 or nb
                nb = j
                while j > 1 and bd[j - 1] > d do
                  bd[j], bv[j] = bd[j - 1], bv[j - 1]; j = j - 1 end
                bd[j], bv[j] = d, kv end end end end end
      if nb > 0 then
        local num, den = 0, 0
        for j = 1, nb do
          local w = 1 / (math.sqrt(bd[j]) + 1e-3)
          num, den = num + w * bv[j], den + w end
        res[ci] = {v = v, exp = num / den, r = v - num / den} end end end
  return res end

-- calibrate per-column residual scale on clean known players ----------
ezr.srand(ezr.the.seed)
local idx = {}
for i = 1, N do idx[i] = i end
local calib = ezr.slice(ezr.shuffle(idx), 1, NCAL)
local calres = {}
for _, i in ipairs(calib) do calres[#calres + 1] = residuals(known[i], i) end

local scale = {}
for ci, c in ipairs(cols) do
  local t = {}
  for _, res in ipairs(calres) do
    if res[ci] then t[#t + 1] = math.abs(res[ci].r) end end
  table.sort(t)
  local mad = #t > 0 and t[math.floor(#t / 2) + 1] or 1
  scale[ci] = math.max(0.5, 1.4826 * mad) end

local function score(res, row)
  local worst, wci, bad = 0, nil, {}
  for ci, c in ipairs(cols) do
    local v = row[c.at]
    if v ~= nil and v ~= "?" then
      if not isnum(v) then bad[#bad + 1] = ci
      else
        local lo, hi = range(c)
        if v < lo or v > hi then bad[#bad + 1] = ci end end end
    if res[ci] then
      local z = math.abs(res[ci].r) / scale[ci]
      if z > worst then worst, wci = z, ci end end end
  local s = worst + BONUS * #bad
  if #bad > 0 then wci = bad[1] end
  return s, wci, worst, #bad end

local cut = 0
for j, i in ipairs(calib) do
  local s = score(calres[j], known[i])
  if s > cut then cut = s end end

-- score the reports ---------------------------------------------------
local scored = {}
for j, r in ipairs(reports) do
  local res = residuals(r, nil)
  local s, wci, z, nbad = score(res, r)
  scored[#scored + 1] = {row = j - 1, s = s, ci = wci, z = z, nbad = nbad,
                         res = res, raw = r} end
table.sort(scored, function(a, b)
  if a.s == b.s then return a.row < b.row end
  return a.s > b.s end)

print(("known players: %d   reports checked: %d"):format(N, #reports))
print(("residual scales calibrated on %d clean players; k=%d neighbours")
  :format(#calib, K))
print(("flag cut-off: score > %.2f (worst score seen on clean players)")
  :format(cut))
print("")
print(("%5s %8s %5s  %-20s %9s %9s"):format(
  "row", "score", "range", "worst cell", "value", "expected"))
local out = {}
for _, s in ipairs(scored) do
  if #out < MAXOUT and s.s > cut then
    out[#out + 1] = tostring(s.row)
    local c = s.ci and cols[s.ci]
    local v = c and s.raw[c.at]
    local e = s.ci and s.res[s.ci] and s.res[s.ci].exp
    print(("%5d %8.2f %5d  %-20s %9s %9s"):format(
      s.row, s.s, s.nbad, c and c.name or "-",
      tostring(isnum(v) and ezr.round(v, 1) or v),
      e and ("%.1f"):format(e) or "-")) end end
if #out == 0 then
  print("(no report beats the clean-player cut-off; showing top 3)")
  for i = 1, math.min(3, #scored) do
    out[#out + 1] = tostring(scored[i].row) end end
print("")
print("A report is suspect when one of its cells is far from what its own")
print("other stats predict (judged against similar known players), or a")
print("value is outside its legal range. 'worst cell' is the likely typo.")

print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
