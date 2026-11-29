-- step5.lua: "Why are the low-rated players low-rated?"
-- Plan:
--  1. Pick 50 players to label. The labels must cover the whole
--     rating range. A free proxy (the mean of PAC,SHO,PAS,DRI,DEF,PHY)
--     splits the 1000 players into 5 strata. We take 10 random players
--     from each stratum and buy their OVR+ and Age- labels.
--  2. Call the bottom third of the labelled players (by OVR) "low".
--     Call the other labelled players "rest".
--  3. For every free column, measure how far the low group falls
--     behind the rest. The blame score is the signed Cohen's d:
--     (rest mean - low mean) / pooled sd. The output also shows the
--     Spearman rank correlation with OVR, a bootstrap check of how
--     often each column makes the top 3, and ezr's cohen+cliffs+ks
--     "same" test.
--  4. Grow an ezr regression tree on OVR, so the scout can read the
--     cuts that separate low-rated players from the others.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local STRATA = 5
local BOOTS  = 300

ezr.srand(ezr.the.seed)

-- load ------------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(PATH) do
  if not header then header = r else rows[#rows+1] = r end end
local at, xat = {}, {}
for j, name in ipairs(header) do
  at[name] = j
  if not tostring(name):find"[+-]$" then xat[#xat+1] = j end end
local OVR, AGE = at["OVR+"], at["Age-"]
print(("loaded %d players, %d free columns"):format(#rows, #xat))

local function num(r, j) return type(r[j]) == "number" and r[j] or nil end

-- 1. stratified sample on a free proxy -----------------------------------
local MAIN = {}
for _, n in ipairs{"PAC","SHO","PAS","DRI","DEF","PHY"} do
  if at[n] then MAIN[#MAIN+1] = at[n] end end
local proxy = {}
for i, r in ipairs(rows) do
  local s, n = 0, 0
  for _, j in ipairs(MAIN) do
    local v = num(r, j); if v then s, n = s + v, n + 1 end end
  proxy[i] = n > 0 and s / n or 0 end
local order = {}
for i = 1, #rows do order[i] = i end
order = ezr.keysort(order, function(i) return proxy[i] end)

local chosen = {}
local per = math.floor(BUDGET / STRATA)
local size = math.floor(#order / STRATA)
for s = 1, STRATA do
  local lo = (s - 1) * size + 1
  local hi = (s == STRATA) and #order or s * size
  for _, i in ipairs(ezr.some(ezr.slice(order, lo, hi), per)) do
    chosen[#chosen+1] = i end end

local lab = {}
for _, i in ipairs(chosen) do
  if oracle.spent() < BUDGET then
    local g = oracle.label(i - 1)
    if type(g["OVR+"]) == "number" then
      local r = rows[i]
      r[OVR] = g["OVR+"]
      r[AGE] = type(g["Age-"]) == "number" and g["Age-"] or "?"
      lab[#lab+1] = r end end end
assert(oracle.spent() <= BUDGET, "over budget")
print(("labels spent: %d (%d players per proxy stratum)")
  :format(oracle.spent(), per))

-- 2. low vs rest -----------------------------------------------------------
lab = ezr.keysort(lab, function(r) return r[OVR] end)
local nlow = math.floor(#lab / 3)
local low, rest = ezr.slice(lab, 1, nlow), ezr.slice(lab, nlow + 1)
local lo_o = ezr.adds(ezr.map(low, function(r) return r[OVR] end))
local re_o = ezr.adds(ezr.map(rest, function(r) return r[OVR] end))
print(("low-rated group: %d players, OVR %d..%d (mean %.1f)")
  :format(#low, low[1][OVR], low[#low][OVR], lo_o.mu))
print(("rest:            %d players, OVR %d..%d (mean %.1f)")
  :format(#rest, rest[1][OVR], rest[#rest][OVR], re_o.mu))

-- 3. per-column blame -------------------------------------------------------
local function vals(rs, j)
  local t = {}
  for _, r in ipairs(rs) do local v = num(r, j); if v then t[#t+1] = v end end
  return t end

local function dsigned(a, b) -- (mean b - mean a) / pooled sd
  if #a < 2 or #b < 2 then return 0 end
  local x, y = ezr.adds(a), ezr.adds(b)
  local sd = math.sqrt(((x.n-1)*x:div()^2 + (y.n-1)*y:div()^2)
                       / (x.n + y.n - 2))
  return (y.mu - x.mu) / (sd + 1e-32) end

local function rankv(v)
  local idx = {}
  for i = 1, #v do idx[i] = i end
  table.sort(idx, function(a, b) return v[a] < v[b] end)
  local r, i = {}, 1
  while i <= #idx do
    local j = i
    while j < #idx and v[idx[j+1]] == v[idx[i]] do j = j + 1 end
    for k = i, j do r[idx[k]] = (i + j) / 2 end
    i = j + 1 end
  return r end

local function pearson(a, b)
  local n, ma, mb = #a, 0, 0
  if n < 3 then return 0 end
  for i = 1, n do ma, mb = ma + a[i], mb + b[i] end
  ma, mb = ma / n, mb / n
  local sab, saa, sbb = 0, 0, 0
  for i = 1, n do
    local da, db = a[i] - ma, b[i] - mb
    sab, saa, sbb = sab + da*db, saa + da*da, sbb + db*db end
  return sab / (math.sqrt(saa * sbb) + 1e-32) end

local stats = {}
for _, j in ipairs(xat) do
  local lv, rv = vals(low, j), vals(rest, j)
  local xs, ys = {}, {}
  for _, r in ipairs(lab) do
    local v = num(r, j); if v then xs[#xs+1], ys[#ys+1] = v, r[OVR] end end
  local ls, rs = ezr.sorted(lv), ezr.sorted(rv)
  stats[#stats+1] = {
    name = header[j], at = j,
    d    = dsigned(lv, rv),
    rho  = pearson(rankv(xs), rankv(ys)),
    lmu  = #lv > 0 and ezr.adds(lv).mu or 0,
    rmu  = #rv > 0 and ezr.adds(rv).mu or 0,
    diff = (#ls > 1 and #rs > 1) and not ezr.same(ls, rs) or false,
    top3 = 0 } end

-- bootstrap: how often is each column in the top 3?
for _ = 1, BOOTS do
  local bl, br = {}, {}
  for _ = 1, #low  do bl[#bl+1] = low[ezr.rand(#low)] end
  for _ = 1, #rest do br[#br+1] = rest[ezr.rand(#rest)] end
  local sc = {}
  for k, s in ipairs(stats) do
    sc[k] = {k, dsigned(vals(bl, s.at), vals(br, s.at))} end
  table.sort(sc, function(a, b) return a[2] > b[2] end)
  for m = 1, 3 do stats[sc[m][1]].top3 = stats[sc[m][1]].top3 + 1 end end

stats = ezr.keysort(stats, function(s) return -s.d end)

print("\nwhere low-rated players fall behind (worst first):")
print(("  %-20s %7s %7s %6s %6s %6s  %s")
  :format("stat", "low", "rest", "d", "rho", "top3%", "test"))
for k, s in ipairs(stats) do
  if k <= 12 then
    print(("  %-20s %7.1f %7.1f %6.2f %6.2f %5.0f%%  %s")
      :format(s.name, s.lmu, s.rmu, s.d, s.rho, 100 * s.top3 / BOOTS,
              s.diff and "different" or "same")) end end

local neg = {}
for _, s in ipairs(stats) do if s.d < -0.3 then neg[#neg+1] = s end end
if #neg > 0 then
  print("\n(stats where low-rated players are actually HIGHER:)")
  for _, s in ipairs(neg) do
    print(("  %-20s low %.1f vs rest %.1f (d %.2f)")
      :format(s.name, s.lmu, s.rmu, s.d)) end end

-- 4. a readable tree on OVR (lower leaf mean = lower rating) ------------------
local tbl = ezr.Tbl({header})
for _, r in ipairs(lab) do tbl:add(r) end
local tree = ezr.Tree(tbl, lab, function(r) return r[OVR] end)
print("\nregression tree on OVR (second column = mean OVR in that branch):")
tree:show(tbl)

-- answer -------------------------------------------------------------------------
local blame = {}
for k = 1, math.min(3, #stats) do blame[k] = stats[k].name end
print(("\nAnswer: low-rated players are low-rated mostly because of weak %s.")
  :format(table.concat(blame, ", ")))
local q = {}
for _, b in ipairs(blame) do q[#q+1] = '"' .. b .. '"' end
print('{"stats": [' .. table.concat(q, ", ") .. ']}')
