-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A future star is a player whose distance to heaven (high OVR+, low Age-)
-- is in the best 10% of the pool. These are good players who are also young.
-- We look for a rule a scout can use by hand:
--   * at most 3 conditions, and all of them must hold
--   * each condition compares one column to a whole number with <= or >=
--   * the rule may use Age- but never OVR+
-- Search method: beam search over thresholds taken from the percentiles of
-- each column, scored by F1 (how well the rule balances precision and recall).
-- A longer rule is kept only if it clearly beats a shorter one. The rule is
-- learned on one half of the data and checked on the other half. Then it is
-- refit on all players.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"
ezr.srand(ezr.the.seed)

local floor = math.floor
local TOP    = 0.10  -- best fraction by d2h = "future star"
local MAXC   = 3     -- max conditions
local BEAM   = 8     -- beam width
local MINSUP = 8     -- a rule must cover at least this many players
local GAIN   = 0.01  -- a longer rule must beat a shorter one by this F1 margin

local t = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(t.cols.all) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing goal columns")

local function num(v) return type(v) == "number" end

-- 1. label the stars
local Y = t:Y()
local ds = {}
for _, r in ipairs(t.rows) do
  if num(r[ovr.at]) and num(r[age.at]) then ds[#ds + 1] = Y(r) end end
table.sort(ds)
local DCUT = ds[math.max(1, floor(TOP * #ds))]
local star = {}
for _, r in ipairs(t.rows) do
  star[r] = num(r[ovr.at]) and num(r[age.at]) and Y(r) <= DCUT or false end

-- 2. candidate conditions: the x columns plus Age-, never OVR+
local cols = {}
for _, c in ipairs(t.cols.x) do
  if c ~= ovr then cols[#cols + 1] = c end end
cols[#cols + 1] = age

local function candidates(rows)
  local out, seen = {}, {}
  for _, c in ipairs(cols) do
    local vs = {}
    for _, r in ipairs(rows) do
      if num(r[c.at]) then vs[#vs + 1] = r[c.at] end end
    table.sort(vs)
    if #vs > 0 then
      for p = 5, 95, 5 do
        local th = floor(vs[math.max(1, math.min(#vs, floor(p / 100 * #vs) + 1))] + 0.5)
        for _, op in ipairs{"<=", ">="} do
          local key = c.name .. op .. th
          if not seen[key] then
            seen[key] = true
            out[#out + 1] = { col = c, op = op, v = th, key = key } end end end end end
  return out end

local function holds(r, cond)
  local v = r[cond.col.at]
  if not num(v) then return false end
  if cond.op == "<=" then return v <= cond.v end
  return v >= cond.v end

local function filter(rows, cond)
  local out = {}
  for _, r in ipairs(rows) do if holds(r, cond) then out[#out + 1] = r end end
  return out end

local function stats(rows, covered)
  local stars, tp = 0, 0
  for _, r in ipairs(rows) do if star[r] then stars = stars + 1 end end
  for _, r in ipairs(covered) do if star[r] then tp = tp + 1 end end
  local p = #covered > 0 and tp / #covered or 0
  local rc = stars > 0 and tp / stars or 0
  local f = (p + rc) > 0 and 2 * p * rc / (p + rc) or 0
  return { f1 = f, prec = p, rec = rc, tp = tp, n = #covered,
           stars = stars, base = #rows > 0 and stars / #rows or 0 } end

local function ruleKey(conds)
  local ks = {}
  for j, c in ipairs(conds) do ks[j] = c.key end
  table.sort(ks)
  return table.concat(ks, "&") end

local function apply(rule, rows)
  local cov = rows
  for _, c in ipairs(rule) do cov = filter(cov, c) end
  return cov end

-- 3. beam search
local function learn(rows)
  local cands = candidates(rows)
  local beam = { { conds = {}, rows = rows } }
  local bestBy = {}  -- best rule found at each length
  for depth = 1, MAXC do
    local nxt, seen = {}, {}
    for _, b in ipairs(beam) do
      local used = {}
      for _, c in ipairs(b.conds) do used[c.col] = true end
      for _, cand in ipairs(cands) do
        if not used[cand.col] then
          local cov = filter(b.rows, cand)
          if #cov >= MINSUP and #cov < #b.rows then
            local conds = {}
            for j, c in ipairs(b.conds) do conds[j] = c end
            conds[#conds + 1] = cand
            local k = ruleKey(conds)
            if not seen[k] then
              seen[k] = true
              nxt[#nxt + 1] = { conds = conds, rows = cov,
                                score = stats(rows, cov).f1 } end end end end end
    if #nxt == 0 then break end
    nxt = ezr.keysort(nxt, function(x) return -x.score end)
    beam = ezr.slice(nxt, 1, BEAM)
    bestBy[depth] = beam[1] end
  -- prefer the shortest rule unless a longer one clearly wins
  local best
  for d = 1, MAXC do
    local b = bestBy[d]
    if b and (not best or b.score > best.score + GAIN) then best = b end end
  return best and best.conds or {} end

local function ruleStr(rule)
  local parts = {}
  for j, c in ipairs(rule) do parts[j] = ("%s %s %d"):format(c.col.name, c.op, c.v) end
  return table.concat(parts, "  AND  ") end

local function report(label, rows, rule)
  local s = stats(rows, apply(rule, rows))
  print(("%-12s n=%4d stars=%3d  flagged=%4d  hits=%3d  precision %5.1f%%  recall %5.1f%%  lift %4.1fx  F1 %.2f")
    :format(label, #rows, s.stars, s.n, s.tp, 100 * s.prec, 100 * s.rec,
            s.base > 0 and s.prec / s.base or 0, s.f1))
  return s end

print(("players: %d   future star = best %d%% by d2h (d2h <= %.3f)")
  :format(#t.rows, floor(100 * TOP + 0.5), DCUT))
do
  local so, sa, k = 0, 0, 0
  for _, r in ipairs(t.rows) do
    if star[r] then so, sa, k = so + r[ovr.at], sa + r[age.at], k + 1 end end
  print(("stars: %d   their mean OVR %.1f, mean Age %.1f (all players: OVR %.1f, Age %.1f)")
    :format(k, so / k, sa / k, ovr.mu, age.mu))
end
print("")

-- 4. honest check: learn on one half, test on the other
local rows = ezr.shuffle(t.rows)
local half = floor(#rows / 2)
local train, test = ezr.slice(rows, 1, half), ezr.slice(rows, half + 1)
local r1 = learn(train)
print("Holdout check (rule learned on half the players):")
print("  rule: " .. ruleStr(r1))
report("  train", train, r1)
report("  test", test, r1)
print("")

-- 5. final rule on everyone
local rule = learn(t.rows)
print("Rule of thumb (learned on all players):")
print("  IF  " .. ruleStr(rule) .. "  THEN  take a closer look")
local s = report("  all", t.rows, rule)
print(("  Among flagged players %.0f%% are future stars, vs %.0f%% at random.")
  :format(100 * s.prec, 100 * s.base))

print("")
print("Some flagged players:")
print(("%5s %5s %5s %6s  %s"):format("row", "OVR", "Age", "d2h", "star?"))
local id = {}
for j, r in ipairs(t.rows) do id[r] = j - 1 end
local shown = 0
for _, r in ipairs(ezr.keysort(apply(rule, t.rows), Y)) do
  if shown >= 10 then break end
  shown = shown + 1
  print(("%5d %5s %5s %6.3f  %s"):format(id[r], tostring(r[ovr.at]),
    tostring(r[age.at]), Y(r), star[r] and "yes" or "no")) end
print("Note: OVR+ is never used; the rule only needs the report's stats and age.")

local parts = {}
for j, c in ipairs(rule) do
  parts[j] = ('["%s", "%s", %d]'):format(c.col.name, c.op, c.v) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
