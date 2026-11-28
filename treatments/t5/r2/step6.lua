-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A future star = close to heaven on both goals (high OVR+, low Age-),
-- i.e. a low d2h. The rule may use only free columns, at most 3
-- conditions, all must hold, each "column <= number" or "column >= number".
-- 1. Spend the 50 labels:
--      - 30 go to ezr's acquirer, which hunts for good players, so the
--        sample holds enough stars to learn from;
--      - 20 go to random players, so the rule also sees ordinary players
--        it must reject.
-- 2. Stars = the best quarter of the labelled players by d2h
--    (d2h is computed after all labels are in, so one scale for all).
-- 3. Beam search over rules of 1..3 conditions. Thresholds are the
--    deciles of each free column among the labelled players. Rules are
--    scored by F0.5 (precision counts more than recall: a scout wants few
--    false alarms), with a Laplace-smoothed precision, a minimum of 3
--    stars covered, and a small penalty per condition.
-- 4. 5-fold cross-validation on the labelled players estimates how well
--    the rule-learning method works on players it did not see.
-- 5. The final rule is applied to all 1,000 players (free columns only).

local ezr    = require"ezr"
local oracle = require"oracle"

local FILE   = "../../../data/scout1000.csv"
local BUDGET = 50
local FOCUS  = 30      -- labels spent by the acquirer
local STARF  = 0.25    -- best quarter of the labelled are "stars"
local BEAM   = 20
local MAXC   = 3
local MINTP  = 3

ezr.srand(ezr.the.seed)

---------------------------------------------------------------- load
local src    = ezr.csv(FILE)
local header = src()
local tbl    = ezr.Tbl{header}
local rowNo, n = {}, -1
for row in src do n = n + 1; rowNo[row] = n; tbl:add(row) end
tbl.model = oracle.model
print(("loaded %d players, %d free columns"):format(#tbl.rows, #tbl.cols.x))

local at = {}
for j, name in ipairs(header) do at[name] = j end
local OVR, AGE = at["OVR+"], at["Age-"]

local function mean(t)
  if #t == 0 then return 0 end
  local s = 0; for _, v in ipairs(t) do s = s + v end; return s / #t end

---------------------------------------------------------------- 1. labels
local lab  = tbl:acquirer(FOCUS)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
print(("acquirer labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

local unl = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then unl[#unl+1] = r end end
unl = ezr.shuffle(unl)
local k = 0
while oracle.spent() < BUDGET and k < #unl do
  k = k + 1
  local r = unl[k]
  tbl:disty(r)          -- buys the label
  seen[r] = true
  lab[#lab+1] = r
end
print(("labelled %d players in total (spent=%d of %d)"):format(
  #lab, oracle.spent(), BUDGET))

---------------------------------------------------------------- 2. stars
local Y = {}
for _, r in ipairs(lab) do Y[r] = tbl:disty(r) end
local byY = ezr.keysort(lab, function(r) return Y[r] end)
local nStar = math.max(MINTP + 1, math.floor(STARF * #lab + 0.5))
local isStar = {}
for j = 1, nStar do isStar[byY[j]] = true end
local sO, sA, oO, oA = {}, {}, {}, {}
for _, r in ipairs(lab) do
  if isStar[r] then sO[#sO+1], sA[#sA+1] = r[OVR], r[AGE]
  else oO[#oO+1], oA[#oA+1] = r[OVR], r[AGE] end
end
print(("stars = best %d labelled by d2h (d2h <= %.3f): mean OVR %.1f, mean Age %.1f")
  :format(nStar, Y[byY[nStar]], mean(sO), mean(sA)))
print(("others: %d players, mean OVR %.1f, mean Age %.1f"):format(#oO, mean(oO), mean(oA)))

---------------------------------------------------------------- 3. rule search
local function holds(r, c)
  local v = r[c.at]
  if type(v) ~= "number" then return false end
  if c.op == "<=" then return v <= c.v else return v >= c.v end
end

local function candidates(rows)
  local out = {}
  for _, col in ipairs(tbl.cols.x) do
    local vs = {}
    for _, r in ipairs(rows) do
      if type(r[col.at]) == "number" then vs[#vs+1] = r[col.at] end end
    table.sort(vs)
    if #vs > 3 then
      local done = {}
      for q = 1, 9 do
        local v = vs[math.max(1, math.min(#vs, math.floor(q / 10 * #vs + 0.5)))]
        v = math.floor(v * 100 + 0.5) / 100
        if not done[v] then
          done[v] = true
          out[#out+1] = {at = col.at, name = col.name, op = ">=", v = v}
          out[#out+1] = {at = col.at, name = col.name, op = "<=", v = v}
        end
      end
    end
  end
  return out
end

local function confusion(conds, rows, star)
  local tp, fp = 0, 0
  for _, r in ipairs(rows) do
    local ok = true
    for _, c in ipairs(conds) do
      if not holds(r, c) then ok = false; break end end
    if ok then if star[r] then tp = tp + 1 else fp = fp + 1 end end
  end
  return tp, fp
end

local function score(tp, fp, nPos, len)
  if tp < MINTP then return -1 end
  local p = (tp + 1) / (tp + fp + 2)
  local r = tp / nPos
  return 1.25 * p * r / (0.25 * p + r + 1e-32) - 0.01 * len
end

local function key(conds)
  local t = {}
  for j, c in ipairs(conds) do t[j] = c.name .. c.op .. c.v end
  table.sort(t)
  return table.concat(t, "&")
end

local function learn(rows, star)
  local nPos = 0
  for _, r in ipairs(rows) do if star[r] then nPos = nPos + 1 end end
  if nPos < MINTP then return {} end
  local cands = candidates(rows)
  local beam, best, bestS = {{conds = {}}}, {}, -math.huge
  for _ = 1, MAXC do
    local nxt, keys = {}, {}
    for _, b in ipairs(beam) do
      local used = {}
      for _, c in ipairs(b.conds) do used[c.at] = true end
      for _, c in ipairs(cands) do
        if not used[c.at] then
          local conds = ezr.copy(b.conds); conds[#conds+1] = c
          local kk = key(conds)
          if not keys[kk] then
            keys[kk] = true
            local tp, fp = confusion(conds, rows, star)
            local s = score(tp, fp, nPos, #conds)
            if s > 0 then nxt[#nxt+1] = {conds = conds, s = s, tp = tp, fp = fp} end
          end
        end
      end
    end
    if #nxt == 0 then break end
    nxt = ezr.keysort(nxt, function(x) return -x.s end)
    if nxt[1].s > bestS then best, bestS = nxt[1].conds, nxt[1].s end
    beam = ezr.slice(nxt, 1, BEAM)
  end
  return best
end

---------------------------------------------------------------- 4. cross-validation
local folds = ezr.shuffle(lab)
local ctp, cfp, cfn, ctn = 0, 0, 0, 0
for f = 0, 4 do
  local train, test = {}, {}
  for j, r in ipairs(folds) do
    if (j - 1) % 5 == f then test[#test+1] = r else train[#train+1] = r end end
  local rule = learn(train, isStar)
  for _, r in ipairs(test) do
    local ok = #rule > 0
    for _, c in ipairs(rule) do if not holds(r, c) then ok = false; break end end
    if ok and isStar[r] then ctp = ctp + 1
    elseif ok then cfp = cfp + 1
    elseif isStar[r] then cfn = cfn + 1
    else ctn = ctn + 1 end
  end
end
print(("\n5-fold cross-validation of the rule learner (labelled players):"))
print(("  stars caught %d of %d, false alarms %d, precision %.2f, base rate %.2f")
  :format(ctp, ctp + cfn, cfp, ctp / math.max(1, ctp + cfp), nStar / #lab))

---------------------------------------------------------------- 5. final rule
local rule = learn(lab, isStar)
local function fmt(v)
  if v % 1 == 0 then return tostring(math.floor(v)) end
  return ("%.2f"):format(v):gsub("0+$", "")
end
print("\nrule of thumb: a future star has")
for _, c in ipairs(rule) do print(("  %s %s %s"):format(c.name, c.op, fmt(c.v))) end

local tp, fp = confusion(rule, lab, isStar)
print(("on the labelled players: matches %d, of which %d stars (precision %.2f, recall %.2f)")
  :format(tp + fp, tp, tp / math.max(1, tp + fp), tp / nStar))

local hit, hO, hA = {}, {}, {}
for _, r in ipairs(tbl.rows) do
  local ok = #rule > 0
  for _, c in ipairs(rule) do if not holds(r, c) then ok = false; break end end
  if ok then
    hit[#hit+1] = rowNo[r]
    if Y[r] then hO[#hO+1], hA[#hA+1] = r[OVR], r[AGE] end
  end
end
print(("on all %d players: the rule flags %d (%.1f%%)"):format(
  #tbl.rows, #hit, 100 * #hit / #tbl.rows))
if #hO > 0 then
  print(("labelled flagged players: mean OVR %.1f, mean Age %.1f (all labelled: OVR %.1f, Age %.1f)")
    :format(mean(hO), mean(hA), mean(ezr.map(lab, OVR)), mean(ezr.map(lab, AGE))))
end
print("first flagged rows: " .. table.concat(ezr.slice(hit, 1, 20), ", "))
print(("total labels spent: %d of %d"):format(oracle.spent(), BUDGET))

local parts = {}
for j, c in ipairs(rule) do
  parts[j] = ('["%s", "%s", %s]'):format(c.name, c.op, fmt(c.v)) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
