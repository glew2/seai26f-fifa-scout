-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A future star is young (low Age-) AND highly rated (high OVR+), which is
-- a small distance to heaven (d2h) in ezr terms.
-- Plan (budget: at most 50 labels):
--   1. spend about half the budget with ezr's acquirer. It steers toward
--      heaven, so we find some actual stars;
--   2. spend the rest by COVERAGE (greedy farthest-point in x-space), so we
--      also see the players a rule must reject;
--   3. call the best quarter of the labelled players (by d2h) "stars";
--   4. beam-search rules of at most 3 conditions "col <= n" / "col >= n" on
--      free columns (integer thresholds), scored by F1 with a smoothed
--      precision. The rule must also match a sensible share (>=2%) of the
--      1,000-player pool, which is free to check;
--   5. report the rule, how it does on the labels, and how much of the pool
--      it flags.
package.path = "../../../?.lua;" .. package.path
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local ACQ    = 25
local BEAM   = 12
local MAXC   = 3
local STARF  = 0.25

ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(PATH))
tbl.model = oracle.model
local idx = {}
for j, r in ipairs(tbl.rows) do idx[r] = j - 1 end
local at = {}
for j, name in ipairs(tbl.cols.names) do at[name] = j end
local ovrAt, ageAt = at["OVR+"], at["Age-"]

for _, r in ipairs(tbl.rows) do
  for _, c in ipairs(tbl.cols.x) do
    if type(r[c.at]) ~= "number" then r[c.at] = c:mid() end
  end
end

--------------------------------------------------------------------------
-- 1. active learning toward heaven
--------------------------------------------------------------------------
tbl:acquirer(ACQ)
print(("acquirer spent %d labels"):format(oracle.spent()))

--------------------------------------------------------------------------
-- 2. coverage picks for the rest of the budget
--------------------------------------------------------------------------
local function isLab(r) return r[ovrAt] ~= "?" end
local P = #tbl.rows
local near = {}
for k = 1, P do near[k] = math.huge end
local function update(r)
  for j = 1, P do
    local d = tbl:distx(tbl.rows[j], r)
    if d < near[j] then near[j] = d end
  end
end
for _, r in ipairs(tbl.rows) do if isLab(r) then update(r) end end
while oracle.spent() < BUDGET do
  local far, fd = nil, -1
  for k = 1, P do
    if not isLab(tbl.rows[k]) and near[k] > fd then far, fd = k, near[k] end
  end
  if not far then break end
  local r = tbl.rows[far]
  tbl:disty(r)                       -- buys the label
  update(r)
end

local L = {}
for _, r in ipairs(tbl.rows) do if isLab(r) then L[#L+1] = r end end
print(("labelled %d players (spent %d of %d)"):format(#L, oracle.spent(), BUDGET))

--------------------------------------------------------------------------
-- 3. who is a star?
--------------------------------------------------------------------------
local n = #L
local dy = {}
for k, r in ipairs(L) do dy[k] = tbl:disty(r) end
local sd = ezr.sorted(dy)
local cutD = sd[math.max(3, math.floor(STARF * n))]
local star, nStar = {}, 0
for k = 1, n do
  star[k] = dy[k] <= cutD
  if star[k] then nStar = nStar + 1 end
end
local so, sa, ro, ra = ezr.Num(), ezr.Num(), ezr.Num(), ezr.Num()
for k, r in ipairs(L) do
  if star[k] then so:add(r[ovrAt]); sa:add(r[ageAt])
  else ro:add(r[ovrAt]); ra:add(r[ageAt]) end
end
print(("stars = best %d labelled by d2h (<= %.3f): mean OVR %.1f age %.1f | others: OVR %.1f age %.1f")
      :format(nStar, cutD, so.mu, sa.mu, ro.mu, ra.mu))

--------------------------------------------------------------------------
-- 4. candidate conditions (integer thresholds from labelled values)
--------------------------------------------------------------------------
local conds = {}
for _, c in ipairs(tbl.cols.x) do
  local seenT = {}
  for _, r in ipairs(L) do
    local v = r[c.at]
    for _, t in ipairs({{">=", math.floor(v)}, {"<=", math.ceil(v)}}) do
      local key = t[1] .. t[2]
      if not seenT[key] then
        seenT[key] = true
        local m, cnt = {}, 0
        for k, rr in ipairs(L) do
          local x = rr[c.at]
          m[k] = (t[1] == ">=" and x >= t[2]) or (t[1] == "<=" and x <= t[2])
          if m[k] then cnt = cnt + 1 end
        end
        if cnt > 0 and cnt < n then
          conds[#conds+1] = {at = c.at, name = c.name, op = t[1], v = t[2], m = m}
        end
      end
    end
  end
end
print(("candidate conditions: %d"):format(#conds))

local function score(m)
  local tp, cnt = 0, 0
  for k = 1, n do
    if m[k] then cnt = cnt + 1; if star[k] then tp = tp + 1 end end
  end
  local p = (tp + 1) / (cnt + 2)
  local rc = tp / math.max(1, nStar)
  local f = (p + rc > 0) and 2 * p * rc / (p + rc) or 0
  return f, tp, cnt
end

local function poolCount(rule)
  local c = 0
  for _, r in ipairs(tbl.rows) do
    local ok = true
    for _, q in ipairs(rule) do
      local x = r[q.at]
      if not ((q.op == ">=" and x >= q.v) or (q.op == "<=" and x <= q.v)) then
        ok = false; break end
    end
    if ok then c = c + 1 end
  end
  return c
end

--------------------------------------------------------------------------
-- beam search
--------------------------------------------------------------------------
local all0 = {}
for k = 1, n do all0[k] = true end
local beam = {{conds = {}, m = all0}}
local found, dedup = {}, {}
for depth = 1, MAXC do
  local next_ = {}
  for _, b in ipairs(beam) do
    local used = {}
    for _, q in ipairs(b.conds) do used[q.at] = true end
    for _, q in ipairs(conds) do
      if not used[q.at] then
        local cs = {}
        for _, z in ipairs(b.conds) do cs[#cs+1] = z end
        cs[#cs+1] = q
        local keys = {}
        for _, z in ipairs(cs) do keys[#keys+1] = z.name .. z.op .. z.v end
        table.sort(keys)
        local key = table.concat(keys, "&")
        if not dedup[key] then
          dedup[key] = true
          local m = {}
          for k = 1, n do m[k] = b.m[k] and q.m[k] end
          local f, tp, cnt = score(m)
          if tp >= 2 then
            local cand = {conds = cs, m = m, f = f, tp = tp, cnt = cnt}
            next_[#next_+1] = cand
            found[#found+1] = cand
          end
        end
      end
    end
  end
  table.sort(next_, function(a, b)
    if a.f ~= b.f then return a.f > b.f end
    return a.cnt < b.cnt end)
  beam = {}
  for k = 1, math.min(BEAM, #next_) do beam[k] = next_[k] end
  if #beam == 0 then break end
end

table.sort(found, function(a, b)
  if math.abs(a.f - b.f) > 1e-9 then return a.f > b.f end
  if #a.conds ~= #b.conds then return #a.conds < #b.conds end
  return a.cnt < b.cnt end)

local best, bestPool
local minPool = math.floor(0.02 * P)
for k = 1, math.min(#found, 500) do
  local pc = poolCount(found[k].conds)
  if pc >= minPool then best, bestPool = found[k], pc; break end
end
if not best and #found > 0 then best = found[1]; bestPool = poolCount(best.conds) end

--------------------------------------------------------------------------
-- 5. report
--------------------------------------------------------------------------
local rule = best and best.conds or {}
local sorted_rule = {}
for _, q in ipairs(rule) do sorted_rule[#sorted_rule+1] = q end

print("\nRule of thumb for a future star (all must hold):")
for _, q in ipairs(sorted_rule) do
  print(("  %s %s %s"):format(q.name, q.op, ezr.show(q.v)))
end
if best then
  print(("on the %d labelled players: flags %d, of which %d are stars (precision %.0f%%, recall %.0f%% of %d stars)")
        :format(n, best.cnt, best.tp, 100 * best.tp / math.max(1, best.cnt),
                100 * best.tp / math.max(1, nStar), nStar))
  local mo, ma, uo, ua = ezr.Num(), ezr.Num(), ezr.Num(), ezr.Num()
  for k, r in ipairs(L) do
    if best.m[k] then mo:add(r[ovrAt]); ma:add(r[ageAt])
    else uo:add(r[ovrAt]); ua:add(r[ageAt]) end
  end
  print(("flagged labelled: mean OVR %.1f, mean age %.1f | not flagged: mean OVR %.1f, mean age %.1f")
        :format(mo.mu, ma.mu, uo.mu, ua.mu))
  print(("on the whole pool the rule flags %d of %d players (%.1f%%)")
        :format(bestPool, P, 100 * bestPool / P))
  print("\nother strong rules:")
  local shown = 0
  for k = 1, #found do
    if found[k] ~= best then
      local parts = {}
      for _, q in ipairs(found[k].conds) do
        parts[#parts+1] = ("%s %s %s"):format(q.name, q.op, ezr.show(q.v)) end
      print(("  F1 %.2f  tp %d/%d  %s"):format(found[k].f, found[k].tp, found[k].cnt,
            table.concat(parts, " AND ")))
      shown = shown + 1
      if shown >= 4 then break end
    end
  end
end
print(("labels spent %d of %d"):format(oracle.spent(), BUDGET))

local out = {}
for _, q in ipairs(sorted_rule) do
  out[#out+1] = ('["%s", "%s", %s]'):format(q.name, q.op, tostring(q.v))
end
print('{"rule": [' .. table.concat(out, ", ") .. ']}')
