-- step9.lua : "Spot a player whose stats look like a data entry error"
-- Plan (no oracle labels needed; every check uses free columns only):
--   1. Learn what "normal" looks like from the 1,000 scout rows. For
--      every free column, fit a ridge regression that predicts it from
--      all the other free columns. Columns hang together: PAC follows
--      Acceleration and Sprint Speed, GK stats follow each other, and
--      so on. Each fit is done twice. The second fit drops scout rows
--      whose residual is over 4 robust sd, so odd scout rows do not
--      bend the model.
--   2. Each column's residual scale is 1.4826 * MAD of its scout
--      residuals, with a floor of 1 point to allow for rounding.
--   3. Each suspect report gets two kinds of evidence:
--        a. hard errors: a cell that is not a number, a stat outside
--           0..100, or Weak foot / Skill moves not a whole number in
--           1..5. Each hard error adds 100 to the score.
--        b. inconsistency: |actual - predicted| / scale for every
--           column. The row keeps its largest such value.
--   4. The cutoff comes from scoring the scout rows the same way: the
--      99th percentile of their scores (at least 5). Reports above the
--      cutoff are suspects, most suspicious first, at most 10. If none
--      pass, the single most suspicious report is shown.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH    = "../../../data/scout1000.csv"
local SUSPECT = "../../../data/suspect_reports.csv"
local LAMBDA  = 1
local MAXOUT  = 10

ezr.srand(ezr.the.seed)

local function load(p)
  local header, rows = nil, {}
  for row in ezr.csv(p) do
    if not header then header = row else rows[#rows+1] = row end
  end
  return header, rows
end

local header, scout = load(PATH)
local _, sus        = load(SUSPECT)

-- Free columns.
local xat = {}
for at, name in ipairs(header) do
  if not name:find"[+-]$" then xat[#xat+1] = at end
end
local P = #xat

local colMean, colSd = {}, {}
for c, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(scout) do
    if type(r[at]) == "number" then s, n = s + r[at], n + 1 end
  end
  local m = n > 0 and s / n or 0
  local v = 0
  for _, r in ipairs(scout) do
    if type(r[at]) == "number" then v = v + (r[at] - m)^2 end
  end
  colMean[c] = m
  colSd[c] = math.sqrt(v / math.max(1, n - 1))
  if colSd[c] < 1e-9 then colSd[c] = 1 end
end

local function cell(r, c)
  local v = r[xat[c]]
  if type(v) == "number" then return v end
  return colMean[c]
end
local function zrow(r)
  local z = {}
  for c = 1, P do z[c] = (cell(r, c) - colMean[c]) / colSd[c] end
  return z
end

local ZS = {}
for j, r in ipairs(scout) do ZS[j] = zrow(r) end

-- Ridge solver (Gaussian elimination with pivoting).
local function solve(A, b, n)
  for i = 1, n do
    local piv = i
    for r = i + 1, n do
      if math.abs(A[r][i]) > math.abs(A[piv][i]) then piv = r end
    end
    A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
    local d = A[i][i]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    for r = i + 1, n do
      local f = A[r][i] / d
      if f ~= 0 then
        for c = i, n do A[r][c] = A[r][c] - f * A[i][c] end
        b[r] = b[r] - f * b[i]
      end
    end
  end
  local w = {}
  for i = n, 1, -1 do
    local s = b[i]
    for c = i + 1, n do s = s - A[i][c] * w[c] end
    local d = A[i][i]
    if math.abs(d) < 1e-12 then d = 1e-12 end
    w[i] = s / d
  end
  return w
end

-- Fit column t from the other columns, using only rows with use[j].
-- Returns a predictor z -> predicted value of column t (original units).
local function fitCol(t, use)
  local feats = {}
  for c = 1, P do if c ~= t then feats[#feats+1] = c end end
  local Q = #feats
  local n, xm, ym = 0, {}, 0
  for k = 1, Q do xm[k] = 0 end
  for j = 1, #ZS do
    if use[j] then
      n = n + 1
      ym = ym + ZS[j][t]
      for k = 1, Q do xm[k] = xm[k] + ZS[j][feats[k]] end
    end
  end
  ym = ym / n
  for k = 1, Q do xm[k] = xm[k] / n end
  local A, b = {}, {}
  for r = 1, Q do
    A[r] = {}
    for c = 1, Q do A[r][c] = 0 end
    A[r][r] = LAMBDA; b[r] = 0
  end
  local xc = {}
  for j = 1, #ZS do
    if use[j] then
      local z = ZS[j]
      for k = 1, Q do xc[k] = z[feats[k]] - xm[k] end
      local yc = z[t] - ym
      for r = 1, Q do
        local xr = xc[r]
        if xr ~= 0 then
          local Ar = A[r]
          for c = 1, Q do Ar[c] = Ar[c] + xr * xc[c] end
          b[r] = b[r] + xr * yc
        end
      end
    end
  end
  local w = solve(A, b, Q)
  return function(z)
    local s = ym
    for k = 1, Q do s = s + w[k] * (z[feats[k]] - xm[k]) end
    return s * colSd[t] + colMean[t]
  end
end

local function mad(t)
  local s = ezr.sorted(t)
  local m = s[math.floor(#s / 2) + 1]
  local d = {}
  for i, v in ipairs(s) do d[i] = math.abs(v - m) end
  d = ezr.sorted(d)
  return 1.4826 * d[math.floor(#d / 2) + 1]
end

-- 1/2. One model per column, fitted twice.
local model, scale = {}, {}
local scoutRes = {}   -- scoutRes[c][j] = residual
for t = 1, P do
  local use = {}
  for j = 1, #ZS do use[j] = true end
  local f = fitCol(t, use)
  local res = {}
  for j = 1, #ZS do res[j] = cell(scout[j], t) - f(ZS[j]) end
  local sc = math.max(1, mad(res))
  for j = 1, #ZS do use[j] = math.abs(res[j]) <= 4 * sc end
  f = fitCol(t, use)
  for j = 1, #ZS do res[j] = cell(scout[j], t) - f(ZS[j]) end
  model[t], scale[t], scoutRes[t] = f, math.max(1, mad(res)), res
end
print(("fitted %d column models on %d scout rows (labels spent=%d)")
      :format(P, #scout, oracle.spent()))

-- 3. Hard checks.
local small = {["Weak foot"] = true, ["Skill moves"] = true}
local function hardErrors(r)
  local errs = {}
  for c, at in ipairs(xat) do
    local v, name = r[at], header[at]
    if v == "?" or v == nil then
      -- missing is not an entry error by itself; imputed with the mean
    elseif type(v) ~= "number" then
      errs[#errs+1] = ("%s=%s (not a number)"):format(name, tostring(v))
    elseif small[name] then
      if v < 1 or v > 5 or v % 1 ~= 0 then
        errs[#errs+1] = ("%s=%s (want 1..5)"):format(name, tostring(v))
      end
    elseif v < 0 or v > 100 then
      errs[#errs+1] = ("%s=%s (want 0..100)"):format(name, tostring(v))
    end
  end
  return errs
end

-- Worst inconsistency in a row: {z, column, actual, expected}.
local function worst(r, z)
  local bz, bc, bp = 0, 1, colMean[1]
  for c = 1, P do
    if type(r[xat[c]]) == "number" then
      local p = model[c](z)
      local e = math.abs(r[xat[c]] - p) / scale[c]
      if e > bz then bz, bc, bp = e, c, p end
    end
  end
  return bz, bc, bp
end

-- 4. Cutoff from the scout rows themselves.
local scoutScores = {}
for j = 1, #ZS do
  local m = 0
  for c = 1, P do
    local e = math.abs(scoutRes[c][j]) / scale[c]
    if e > m then m = e end
  end
  scoutScores[j] = m
end
local ss = ezr.sorted(scoutScores)
local CUT = math.max(5, ss[math.max(1, math.floor(0.99 * #ss))])
print(("cutoff = %.2f (99th percentile of scout-row inconsistency, min 5)")
      :format(CUT))

-- Score the suspect reports.
local scored = {}
for i, r in ipairs(sus) do
  local z = zrow(r)
  local errs = hardErrors(r)
  local wz, wc, wp = worst(r, z)
  scored[#scored+1] = {id = i - 1, score = 100 * #errs + wz, errs = errs,
                       wz = wz, wc = wc, wp = wp, row = r}
end
scored = ezr.keysort(scored, function(s) return -s.score end)

local picks = {}
for _, s in ipairs(scored) do
  if #picks < MAXOUT and s.score > CUT then picks[#picks+1] = s end
end
if #picks == 0 and scored[1] then picks[1] = scored[1] end

print(("\n%d of %d reports look like data entry errors (most suspicious first):")
      :format(#picks, #sus))
print(("%6s %8s  %s"):format("report", "score", "why"))
for _, s in ipairs(picks) do
  local why
  if #s.errs > 0 then
    why = table.concat(s.errs, "; ")
  else
    local at = xat[s.wc]
    why = ("%s=%s but the other stats suggest about %.0f (%.1f sd off)")
          :format(header[at], tostring(s.row[at]), s.wp, s.wz)
  end
  print(("%6d %8.2f  %s"):format(s.id, s.score, why))
end

print("\nnext most unusual reports (below the cutoff, for reference):")
local shown = 0
for _, s in ipairs(scored) do
  local inPicks = false
  for _, p in ipairs(picks) do if p == s then inPicks = true end end
  if not inPicks and shown < 3 then
    shown = shown + 1
    print(("%6d %8.2f  %s=%s, expected ~%.0f")
          :format(s.id, s.score, header[xat[s.wc]],
                  tostring(s.row[xat[s.wc]]), s.wp))
  end
end
print(("(labels spent=%d)"):format(oracle.spent()))

local ids = {}
for _, s in ipairs(picks) do ids[#ids+1] = tostring(s.id) end
print('{"suspects": [' .. table.concat(ids, ", ") .. ']}')
