-- step5.lua : "Why are the low-rated players low-rated?"
-- Plan (at most 50 oracle labels):
--   1. Standardise the free columns of the 1,000 scout rows.
--   2. Run k-means (k=50) and buy the label of the row nearest each
--      centre. The labels then cover every kind of player, so the
--      low-rated ones are not missed.
--   3. Call the bottom third of the labelled players (by OVR+) "low".
--      Everyone else is "rest".
--   4. For every free column, measure how far the low group trails
--      the rest:
--        a. gap = (mean rest - mean low) / pooled sd (a signed Cohen's d),
--        b. ezr's cliffs delta and "same" test (is the gap real?),
--        c. Spearman rho between the column and OVR over all labels.
--   5. Blame = columns where the low group is clearly worse
--      (gap > 0, rho > 0), ranked by gap. The top 3 are the answer.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local K      = 50
local BUDGET = 50

ezr.srand(ezr.the.seed)

-- 1. Load the data.
local header, rows = nil, {}
for row in ezr.csv(PATH) do
  if not header then header = row else rows[#rows+1] = row end
end

local xat = {}
for at, name in ipairs(header) do
  if not name:find"[+-]$" then xat[#xat+1] = at end
end
local P = #xat

local colMean, colSd = {}, {}
for c, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[at]) == "number" then s, n = s + r[at], n + 1 end
  end
  local m = n > 0 and s / n or 0
  local v = 0
  for _, r in ipairs(rows) do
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

local Z = {}
for j, r in ipairs(rows) do
  local z = {}
  for c = 1, P do z[c] = (cell(r, c) - colMean[c]) / colSd[c] end
  Z[j] = z
end

local function d2(a, b)
  local s = 0
  for c = 1, P do local d = a[c] - b[c]; s = s + d * d end
  return s
end

-- 2. k-means, then label the row nearest each centre.
local idxs = {}
for j = 1, #Z do idxs[j] = j end
local cent = {}
for _, j in ipairs(ezr.some(idxs, K)) do cent[#cent+1] = ezr.copy(Z[j]) end
local assign = {}
for _ = 1, 10 do
  for j = 1, #Z do
    local best, bd = 1, math.huge
    for k = 1, #cent do
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = k, d end
    end
    assign[j] = best
  end
  for k = 1, #cent do
    local s, n = {}, 0
    for c = 1, P do s[c] = 0 end
    for j = 1, #Z do
      if assign[j] == k then
        n = n + 1
        for c = 1, P do s[c] = s[c] + Z[j][c] end
      end
    end
    if n > 0 then for c = 1, P do cent[k][c] = s[c] / n end end
  end
end

local chosen, taken = {}, {}
for k = 1, #cent do
  local best, bd = nil, math.huge
  for j = 1, #Z do
    if not taken[j] then
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = j, d end
    end
  end
  if best and #chosen < BUDGET then
    taken[best] = true; chosen[#chosen+1] = best
  end
end

local lab = {}   -- list of {j=row index (1-based), ovr=}
for _, j in ipairs(chosen) do
  if oracle.spent() < BUDGET or taken[j] then
    local got = oracle.label(j - 1)
    if type(got["OVR+"]) == "number" then
      lab[#lab+1] = {j = j, ovr = got["OVR+"]}
    end
  end
end
print(("labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

-- 3. Low = bottom third by OVR.
lab = ezr.keysort(lab, function(p) return p.ovr end)
local nLow = math.max(3, math.floor(#lab / 3))
local low, rest = {}, {}
for i, p in ipairs(lab) do
  if i <= nLow then low[#low+1] = p else rest[#rest+1] = p end
end
local cutOvr = lab[nLow].ovr
print(("low-rated group: bottom %d players (OVR <= %s); rest: %d players")
      :format(#low, tostring(cutOvr), #rest))

-- helpers
local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0
end
local function median(t)
  local s = ezr.sorted(t)
  local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2
end
local function ranksOf(xs)
  local idx = {}
  for i = 1, #xs do idx[i] = i end
  table.sort(idx, function(a, b) return xs[a] < xs[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and xs[idx[j+1]] == xs[idx[i]] do j = j + 1 end
    local avg = (i + j) / 2
    for k = i, j do r[idx[k]] = avg end
    i = j + 1
  end
  return r
end
local function pearson(a, b)
  local ma, mb = mean(a), mean(b)
  local sab, saa, sbb = 0, 0, 0
  for i = 1, #a do
    local da, db = a[i] - ma, b[i] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db
  end
  if saa == 0 or sbb == 0 then return 0 end
  return sab / math.sqrt(saa * sbb)
end

-- 4. Score every free column.
local ovrs = {}
for i, p in ipairs(lab) do ovrs[i] = p.ovr end
local rOvr = ranksOf(ovrs)

local scores = {}
for c, at in ipairs(xat) do
  local lv, rv, all = {}, {}, {}
  for _, p in ipairs(low)  do lv[#lv+1] = cell(rows[p.j], c) end
  for _, p in ipairs(rest) do rv[#rv+1] = cell(rows[p.j], c) end
  for i, p in ipairs(lab)  do all[i] = cell(rows[p.j], c) end
  local ln, rn = #lv, #rv
  local lm, rm = mean(lv), mean(rv)
  local lvv, rvv = 0, 0
  for _, v in ipairs(lv) do lvv = lvv + (v - lm)^2 end
  for _, v in ipairs(rv) do rvv = rvv + (v - rm)^2 end
  local sd = math.sqrt((lvv + rvv) / math.max(1, ln + rn - 2))
  local gap = (rm - lm) / (sd + 1e-32)
  local ls, rs = ezr.sorted(lv), ezr.sorted(rv)
  local cl = ezr.cliffs(ls, rs)
  local real = not ezr.same(ls, rs)
  local rho = pearson(ranksOf(all), rOvr)
  scores[#scores+1] = {name = header[at], gap = gap, cliffs = cl,
                       real = real, rho = rho,
                       lowMed = median(lv), restMed = median(rv)}
end

-- 5. Blame: low group clearly worse, and the stat rises with OVR.
local blamed = {}
for _, s in ipairs(scores) do
  if s.gap > 0 and s.rho > 0 then blamed[#blamed+1] = s end
end
blamed = ezr.keysort(blamed, function(s) return -s.gap end)
if #blamed < 3 then   -- fall back: any column, by gap
  blamed = ezr.keysort(scores, function(s) return -s.gap end)
end

print("\nfree columns where low-rated players fall furthest behind:")
print(("%4s %-20s %7s %7s %6s %6s %6s  %s"):format(
  "rank", "column", "lowMed", "restMed", "gap", "cliffs", "rho", "real gap?"))
for i = 1, math.min(12, #blamed) do
  local s = blamed[i]
  print(("%4d %-20s %7.1f %7.1f %6.2f %6.2f %6.2f  %s"):format(
    i, s.name, s.lowMed, s.restMed, s.gap, s.cliffs, s.rho,
    s.real and "yes" or "noise"))
end

local top = {}
for i = 1, math.min(3, #blamed) do top[i] = blamed[i].name end

print(("\nAnswer: low-rated players are low-rated mostly because of weak %s.")
      :format(table.concat(top, ", ")))
print(("(based on %d labelled players; labels spent=%d)")
      :format(#lab, oracle.spent()))

local q = {}
for i, n in ipairs(top) do q[i] = '"' .. n:gsub('"', '\\"') .. '"' end
print('{"stats": [' .. table.concat(q, ", ") .. ']}')
