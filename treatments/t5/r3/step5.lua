-- step5.lua : "Why are the low-rated players low-rated?"
-- Strategy:
--   1) Spend the 50 labels on a spread of the 1000 players. Players are
--      ordered by a free quality proxy (the mean of the top-3 face stats)
--      and picked at even steps, so both weak and strong players get labels.
--   2) Split the labelled players by their true OVR+. The bottom third is
--      "low-rated" and the other two thirds are "the rest".
--   3) For every free column, measure how far the low-rated players fall
--      behind the rest. The main measure is a signed Cliff's delta: +1 means
--      every low player is below every other player on that column. Cohen's d
--      breaks ties, and ezr.same() reports whether the gap is real. Spearman
--      correlation with OVR+ is printed as a second view.
--   4) The columns where the low-rated players fall furthest behind are the
--      ones "most to blame".
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(PATH)
local header = src()
local rows   = {}
for r in src do rows[#rows+1] = r end

local at = {}
for j, name in ipairs(header) do at[name] = j end

local free = {}
for j, name in ipairs(header) do
  if not name:find"[+-]$" then free[#free+1] = {name = name, at = j} end
end

local function num(r, name)
  local v = r[at[name]]
  return type(v) == "number" and v or nil
end

---------------------------------------------------------------- choose whom to label
local FACE = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local function proxy(r)
  local f = {}
  for _, n in ipairs(FACE) do f[#f+1] = num(r, n) or 0 end
  table.sort(f, function(x, y) return x > y end)
  return (f[1] + f[2] + f[3]) / 3
end

local order = {}
for i = 1, #rows do order[i] = {i = i - 1, p = proxy(rows[i])} end
table.sort(order, function(x, y)
  if x.p == y.p then return x.i < y.i end
  return x.p < y.p end)

local chosen, seen = {}, {}
for k = 0, BUDGET - 1 do
  local pos = math.floor(k * (#order - 1) / (BUDGET - 1) + 0.5) + 1
  local i = order[pos].i
  if not seen[i] then seen[i] = true; chosen[#chosen+1] = i end
end

local lab = {}
for _, i in ipairs(chosen) do
  local g = oracle.label(i)
  lab[#lab+1] = {i = i, row = rows[i + 1], ovr = g["OVR+"], age = g["Age-"]}
end
print(("labels spent: %d"):format(oracle.spent()))

---------------------------------------------------------------- low vs rest
table.sort(lab, function(a, b)
  if a.ovr == b.ovr then return a.i < b.i end
  return a.ovr < b.ovr end)
local nlow = math.floor(#lab / 3)
local cutOVR = lab[nlow].ovr
local low, rest = {}, {}
for j, p in ipairs(lab) do
  if j <= nlow then low[#low+1] = p else rest[#rest+1] = p end
end
print(("low-rated: bottom third of labelled players, n=%d, OVR+ <= %s")
      :format(#low, ezr.show(cutOVR)))
print(("the rest : n=%d, OVR+ %s..%s"):format(#rest,
      ezr.show(rest[1].ovr), ezr.show(rest[#rest].ovr)))

local function mean(t)
  local s = 0; for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0 end
local function median(t)
  local s = ezr.sorted(t); local n = #s
  if n == 0 then return 0 end
  if n % 2 == 1 then return s[(n+1)/2] end
  return (s[n/2] + s[n/2+1]) / 2 end

-- signed cliffs: +1 when rest values are always above low values
local function signedCliffs(hi, lo)
  local gt, lt = 0, 0
  for _, x in ipairs(hi) do
    for _, y in ipairs(lo) do
      if x > y then gt = gt + 1 elseif x < y then lt = lt + 1 end
    end
  end
  return (gt - lt) / math.max(1, #hi * #lo) end

local function ranksOf(t)
  local idx = {}
  for j = 1, #t do idx[j] = j end
  table.sort(idx, function(a, b)
    if t[a] == t[b] then return a < b end
    return t[a] < t[b] end)
  local rk, j = {}, 1
  while j <= #idx do
    local k = j
    while k < #idx and t[idx[k+1]] == t[idx[j]] do k = k + 1 end
    for m = j, k do rk[idx[m]] = (j + k) / 2 end
    j = k + 1
  end
  return rk end

local function pearson(a, b)
  local ma, mb = mean(a), mean(b)
  local sab, saa, sbb = 0, 0, 0
  for j = 1, #a do
    local da, db = a[j] - ma, b[j] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db
  end
  if saa == 0 or sbb == 0 then return 0 end
  return sab / math.sqrt(saa * sbb) end

local results = {}
for _, c in ipairs(free) do
  local lv, rv, xs, ys = {}, {}, {}, {}
  for _, p in ipairs(low) do
    local v = num(p.row, c.name)
    if v then lv[#lv+1] = v; xs[#xs+1] = v; ys[#ys+1] = p.ovr end
  end
  for _, p in ipairs(rest) do
    local v = num(p.row, c.name)
    if v then rv[#rv+1] = v; xs[#xs+1] = v; ys[#ys+1] = p.ovr end
  end
  if #lv > 1 and #rv > 1 then
    local ls, rs = ezr.sorted(lv), ezr.sorted(rv)
    local d = ezr.cohen(ls, rs)
    if mean(rv) < mean(lv) then d = -d end
    results[#results+1] = {
      name = c.name, lowMed = median(lv), restMed = median(rv),
      cl = signedCliffs(rv, lv), d = d,
      same = ezr.same(ls, rs),
      rho = pearson(ranksOf(xs), ranksOf(ys)) }
  end
end

table.sort(results, function(a, b)
  if a.cl ~= b.cl then return a.cl > b.cl end
  if a.d  ~= b.d  then return a.d  > b.d  end
  return a.name < b.name end)

print("\nHow far the low-rated players fall behind, per free column")
print("(cliffs: +1 = low players always below the rest; worst first)")
print(("%4s %-20s %7s %7s %7s %6s %6s  %s"):format(
  "rank", "column", "lowMed", "restMed", "cliffs", "cohen", "rho", "real gap?"))
for j, r in ipairs(results) do
  print(("%4d %-20s %7.1f %7.1f %7.2f %6.2f %6.2f  %s"):format(
    j, r.name, r.lowMed, r.restMed, r.cl, r.d, r.rho,
    r.same and "no" or "YES"))
end

local top = {}
for j = 1, math.min(3, #results) do top[#top+1] = results[j] end

print("\nAnswer: low-rated players are low-rated mostly because they are weak at:")
for j, r in ipairs(top) do
  print(("  %d. %-15s low players median %.0f vs %.0f for the rest (cliffs %.2f)")
        :format(j, r.name, r.lowMed, r.restMed, r.cl))
end
print("(Caveat: based on 50 labelled players; this is association, not cause.)")

local strs = {}
for _, r in ipairs(top) do strs[#strs+1] = '"' .. r.name .. '"' end
print('{"stats": [' .. table.concat(strs, ", ") .. ']}')
