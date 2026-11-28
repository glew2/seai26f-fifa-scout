-- step5.lua: "Why are the low-rated players low-rated?"
-- 1. Choose 50 players to label so that low, middle and high ratings are all
--    covered: rank all 1,000 players by a free proxy of quality (best-3 face
--    stats plus Reactions), cut that ranking into 50 equal bins, and label one
--    random player per bin. OVR+ (and Age-) are bought from the oracle.
-- 2. Call the bottom third of the labelled players by OVR+ "low-rated".
-- 3. For every free column, measure how much low values go with low ratings:
--      - spearman(column, OVR+) over all labelled players;
--      - signed Cliff's delta: how often the rest beat the low-rated group
--        on that column, minus how often they lose (a rank effect size);
--      - ezr.same (cohen + cliffs + ks) to say whether the gap is real.
--    Blame = mean of spearman and signed cliffs. Only columns where the
--    low-rated group is lower count, and the 3 highest are the answer.
-- 4. An ezr regression tree on OVR+ shows the same story as rules.

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local tbl    = ezr.Tbl{header}
for row in src do tbl:add(row) end
print(("loaded %d players, %d free columns"):format(#tbl.rows, #tbl.cols.x))

local at = {}
for j, name in ipairs(header) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

local function num(v) return type(v) == "number" and v or nil end
local function mean(t) local s = 0; for _, v in ipairs(t) do s = s + v end; return s / #t end

---------------------------------------------------------------- 1. choose whom to label
local MAIN = {"PAC","SHO","PAS","DRI","DEF","PHY"}
local function proxy(r)
  local six = {}
  for _, nm in ipairs(MAIN) do six[#six+1] = num(r[at[nm]]) or 50 end
  table.sort(six, function(a, b) return a > b end)
  return (six[1] + six[2] + six[3]) / 3 + (num(r[at["Reactions"]]) or 50)
end

local idx = {}
for i = 1, #tbl.rows do idx[i] = i end
local order = ezr.keysort(idx, function(i) return proxy(tbl.rows[i]) end)
local chosen = {}
local per = #order / BUDGET
for b = 0, BUDGET - 1 do
  local lo = math.floor(b * per) + 1
  local hi = math.max(lo, math.floor((b + 1) * per))
  chosen[#chosen+1] = order[ezr.rand(lo, hi)]
end

local lab = {}
for _, i in ipairs(chosen) do
  local got = oracle.label(i - 1)
  local r = tbl.rows[i]
  r[OVR], r[AGE] = got["OVR+"], got["Age-"]
  lab[#lab+1] = r
end
print(("labelled %d players across the quality range (spent=%d of %d)"):format(
  #lab, oracle.spent(), BUDGET))

---------------------------------------------------------------- 2. low-rated group
local byOvr = ezr.keysort(lab, function(r) return r[OVR] end)
local nLow  = math.floor(#byOvr / 3)
local isLow = {}
for j = 1, nLow do isLow[byOvr[j]] = true end
local cutOvr = byOvr[nLow][OVR]
local lowO, restO = {}, {}
for _, r in ipairs(lab) do
  if isLow[r] then lowO[#lowO+1] = r[OVR] else restO[#restO+1] = r[OVR] end
end
print(("low-rated = bottom third: %d players with OVR <= %s (mean %.1f); rest: %d (mean %.1f)")
  :format(#lowO, tostring(cutOvr), mean(lowO), #restO, mean(restO)))

---------------------------------------------------------------- 3. blame each column
local function rank(xs)
  local id = {}
  for i = 1, #xs do id[i] = i end
  table.sort(id, function(a, b) return xs[a] < xs[b] end)
  local r, i = {}, 1
  while i <= #id do
    local j = i
    while j < #id and xs[id[j+1]] == xs[id[i]] do j = j + 1 end
    for k = i, j do r[id[k]] = (i + j) / 2 end
    i = j + 1
  end
  return r
end
local function pearson(x, y)
  local mx, my = mean(x), mean(y)
  local sxy, sxx, syy = 0, 0, 0
  for i = 1, #x do
    local a, b = x[i] - mx, y[i] - my
    sxy, sxx, syy = sxy + a*b, sxx + a*a, syy + b*b
  end
  return sxy / (math.sqrt(sxx * syy) + 1e-32)
end
local function spearman(x, y) return pearson(rank(x), rank(y)) end
local function signedCliffs(rest, low)   -- >0 when rest tend to be higher
  local gt, lt = 0, 0
  for _, a in ipairs(rest) do
    for _, b in ipairs(low) do
      if a > b then gt = gt + 1 elseif a < b then lt = lt + 1 end
    end
  end
  return (gt - lt) / (#rest * #low)
end

local stats = {}
for _, c in ipairs(tbl.cols.x) do
  local xs, ys, lo, hi = {}, {}, {}, {}
  for _, r in ipairs(lab) do
    local v = num(r[c.at])
    if v then
      xs[#xs+1], ys[#ys+1] = v, r[OVR]
      if isLow[r] then lo[#lo+1] = v else hi[#hi+1] = v end
    end
  end
  if #xs > 3 and #lo > 1 and #hi > 1 then
    local rho = spearman(xs, ys)
    local cd  = signedCliffs(hi, lo)
    stats[#stats+1] = {name = c.name, rho = rho, cliffs = cd,
                       lowMu = mean(lo), restMu = mean(hi),
                       real = not ezr.same(ezr.sorted(lo), ezr.sorted(hi)),
                       blame = (rho + cd) / 2}
  end
end
stats = ezr.keysort(stats, function(s) return -s.blame end)

print("\ncolumns ranked by blame (low-rated players are lower here):")
print(("%4s %-20s %8s %8s %7s %7s %7s  %s"):format(
  "rank", "column", "low mu", "rest mu", "rho", "cliffs", "blame", "gap"))
for j = 1, math.min(15, #stats) do
  local s = stats[j]
  print(("%4d %-20s %8.1f %8.1f %7.3f %7.3f %7.3f  %s"):format(j, s.name,
    s.lowMu, s.restMu, s.rho, s.cliffs, s.blame, s.real and "real" or "same"))
end

local answer = {}
for _, s in ipairs(stats) do
  if #answer < 3 and s.lowMu < s.restMu and s.real then answer[#answer+1] = s.name end
end
for _, s in ipairs(stats) do   -- fall back if fewer than 3 "real" gaps
  if #answer >= 3 then break end
  local dup = false
  for _, a in ipairs(answer) do if a == s.name then dup = true end end
  if not dup then answer[#answer+1] = s.name end
end

---------------------------------------------------------------- 4. tree on OVR+
print("\nregression tree on OVR+ (the 'd2h' column here is mean OVR; lower first):")
local tree = ezr.Tree(tbl, lab, function(r) return r[OVR] end)
tree:show(tbl)

print(("\nanswer: low-rated players are low-rated mostly because of low %s")
  :format(table.concat(answer, ", ")))
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))
local q = {}
for j, nm in ipairs(answer) do q[j] = '"' .. nm .. '"' end
print('{"stats": [' .. table.concat(q, ", ") .. ']}')
