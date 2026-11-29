-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A future star is a player near "heaven": high OVR+ and low Age-.
-- Plan:
--  1. Spend at most 50 labels. Active learning (the ezr acquirer)
--     gets 35 of them, which finds good young players. The other 15
--     go to random unlabelled players, so the rule also sees
--     ordinary players to contrast with.
--  2. Rank the labelled players by distance to heaven (d2h). The best
--     quarter are the "stars". Everyone else is "not a star".
--  3. Build candidate conditions. Each one is a free column compared
--     with <= or >= to a threshold. Thresholds are the whole-file
--     deciles of that column, rounded to whole numbers, so they are
--     easy to apply by hand.
--  4. Run a beam search over rules of 1 to 3 conditions, all of which
--     must hold. Each column is used at most once per rule. Score each
--     rule by F0.5 on the labelled players, which weights precision
--     over recall. A longer rule must strictly beat the best shorter
--     rule it extends.
--  5. Show the rule, its hits and misses on the labelled players, and
--     how many of the 1000 players it flags.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local ACQ    = 35
local STARF  = 0.25
local BEAM   = 30
local MAXC   = 3
local MINTP  = 3

ezr.srand(ezr.the.seed)

-- load -------------------------------------------------------------------
local rows, idx, header = {}, {}, nil
for r in ezr.csv(PATH) do
  if not header then header = r
  else rows[#rows+1] = r; idx[r] = #rows - 1 end end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end
tbl.model = oracle.model
local OVR, AGE
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then OVR = c.at end
  if c.name == "Age-" then AGE = c.at end end
print(("loaded %d players, %d free columns"):format(#rows, #tbl.cols.x))

-- 1. labels: active learning, then random contrast ------------------------
local lab = tbl:acquirer(ACQ)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local pool = {}
for _, r in ipairs(rows) do if not seen[r] then pool[#pool+1] = r end end
pool = ezr.shuffle(pool)
local j = 1
while oracle.spent() < BUDGET and j <= #pool do
  tbl:disty(pool[j]); lab[#lab+1] = pool[j]; j = j + 1 end
assert(oracle.spent() <= BUDGET, "over budget")
print(("labels spent: %d (%d by active learning, %d random)")
  :format(oracle.spent(), ACQ, #lab - ACQ))

-- 2. who is a star ---------------------------------------------------------
-- Compute d2h only after every label is in, so all rows share one scale.
local D2H = {}
for _, r in ipairs(lab) do D2H[r] = tbl:disty(r) end
lab = ezr.keysort(lab, function(r) return D2H[r] end)
local nstar = math.max(MINTP, math.floor(STARF * #lab))
local star = {}
for k, r in ipairs(lab) do star[r] = k <= nstar end
local so = ezr.adds(ezr.map(ezr.slice(lab, 1, nstar), function(r) return r[OVR] end))
local sa = ezr.adds(ezr.map(ezr.slice(lab, 1, nstar), function(r) return r[AGE] end))
local ro = ezr.adds(ezr.map(ezr.slice(lab, nstar+1), function(r) return r[OVR] end))
local ra = ezr.adds(ezr.map(ezr.slice(lab, nstar+1), function(r) return r[AGE] end))
print(("stars  : best %d labelled by d2h, mean OVR %.1f, mean Age %.1f")
  :format(nstar, so.mu, sa.mu))
print(("others : %d labelled, mean OVR %.1f, mean Age %.1f")
  :format(#lab - nstar, ro.mu, ra.mu))

-- 3. candidate conditions --------------------------------------------------
local conds = {}
for _, c in ipairs(tbl.cols.x) do
  local vs = {}
  for _, r in ipairs(rows) do
    if type(r[c.at]) == "number" then vs[#vs+1] = r[c.at] end end
  table.sort(vs)
  if #vs > 0 then
    local done = {}
    for q = 1, 9 do
      local v = math.floor(vs[math.max(1, math.floor(q / 10 * #vs))] + 0.5)
      if not done[v] then
        done[v] = true
        conds[#conds+1] = {at=c.at, name=c.name, op=">=", v=v}
        conds[#conds+1] = {at=c.at, name=c.name, op="<=", v=v} end end end end
print(("candidate conditions: %d"):format(#conds))

local function holds(c, r)
  local x = r[c.at]
  if type(x) ~= "number" then return false end
  if c.op == ">=" then return x >= c.v else return x <= c.v end end

local function matches(rule, r)
  for _, c in ipairs(rule) do if not holds(c, r) then return false end end
  return true end

local function confusion(rule)
  local tp, fp = 0, 0
  for _, r in ipairs(lab) do
    if matches(rule, r) then
      if star[r] then tp = tp + 1 else fp = fp + 1 end end end
  return tp, fp end

local function score(rule)
  local tp, fp = confusion(rule)
  if tp < MINTP then return -1 end
  local prec, rec = tp / (tp + fp), tp / nstar
  return 1.25 * prec * rec / (0.25 * prec + rec + 1e-32) end

-- 4. beam search -------------------------------------------------------------
local function key(rule)
  local t = {}
  for _, c in ipairs(rule) do t[#t+1] = c.name .. c.op .. c.v end
  table.sort(t); return table.concat(t, "&") end

local beam = {}
for _, c in ipairs(conds) do
  local rule = {c}
  beam[#beam+1] = {rule=rule, s=score(rule)} end
beam = ezr.keysort(beam, function(b) return -b.s end)
local best = beam[1]
beam = ezr.slice(beam, 1, BEAM)

for _ = 2, MAXC do
  local nxt, seenk = {}, {}
  for _, b in ipairs(beam) do
    local used = {}
    for _, c in ipairs(b.rule) do used[c.at] = true end
    for _, c in ipairs(conds) do
      if not used[c.at] then
        local rule = ezr.copy(b.rule); rule[#rule+1] = c
        local k = key(rule)
        if not seenk[k] then
          seenk[k] = true
          local s = score(rule)
          if s > b.s then nxt[#nxt+1] = {rule=rule, s=s} end end end end end
  if #nxt == 0 then break end
  nxt = ezr.keysort(nxt, function(b) return -b.s end)
  if nxt[1].s > best.s then best = nxt[1] end
  beam = ezr.slice(nxt, 1, BEAM) end

local rule = best.rule

-- 5. report ---------------------------------------------------------------------
print("\nRule of thumb: a player is a likely future star if ALL of these hold:")
for _, c in ipairs(rule) do
  print(("  %-20s %s %d"):format(c.name, c.op, c.v)) end

local tp, fp = confusion(rule)
local fn = nstar - tp
print(("\non the %d labelled players: %d stars caught, %d false alarms, %d stars missed")
  :format(#lab, tp, fp, fn))
print(("  precision %.2f, recall %.2f, F0.5 %.2f (base rate of stars %.2f)")
  :format(tp / math.max(1, tp + fp), tp / nstar, best.s, nstar / #lab))

local inO, inA, outO, outA = {}, {}, {}, {}
for _, r in ipairs(lab) do
  if matches(rule, r) then inO[#inO+1], inA[#inA+1] = r[OVR], r[AGE]
  else outO[#outO+1], outA[#outA+1] = r[OVR], r[AGE] end end
if #inO > 0 and #outO > 0 then
  print(("  labelled players the rule flags : mean OVR %.1f, mean Age %.1f (n=%d)")
    :format(ezr.adds(inO).mu, ezr.adds(inA).mu, #inO))
  print(("  labelled players it passes over : mean OVR %.1f, mean Age %.1f (n=%d)")
    :format(ezr.adds(outO).mu, ezr.adds(outA).mu, #outO)) end

local flagged = {}
for _, r in ipairs(rows) do
  if matches(rule, r) then flagged[#flagged+1] = idx[r] end end
print(("\nacross all %d players the rule flags %d (%.1f%%) for a closer look")
  :format(#rows, #flagged, 100 * #flagged / #rows))
local show = {}
for k = 1, math.min(15, #flagged) do show[k] = tostring(flagged[k]) end
if #show > 0 then
  print("  first flagged rows: " .. table.concat(show, ", ")) end

local out = {}
for _, c in ipairs(rule) do
  local nm = c.name:gsub('\\', '\\\\'):gsub('"', '\\"')
  out[#out+1] = ('["%s", "%s", %d]'):format(nm, c.op, c.v) end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
