-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A future star is a player in the best 10% by distance to heaven
-- (high OVR+, low Age-). This is the same test that step1 and step4 use.
-- Grow the rule greedily with ezr's discretizer, as step5 does.
-- 1. Find the best single cut on star-ness (1 = star, 0 = not) over
--    the stats plus Age-. OVR+ is never a candidate.
-- 2. Keep the side of the cut with more stars.
-- 3. Repeat on the kept rows, up to 3 conditions.
local ezr = require"ezr"

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))
local age = tbl.cols.y[2]
local TOP = 0.10

-- who counts as a star (same cut style as step4)
local ys   = ezr.sorted(ezr.map(tbl.rows, tbl:Y()))
local cut  = ys[math.max(1, math.floor(TOP * #ys))]
local star = {}
for _, r in ipairs(tbl.rows) do star[r] = tbl:disty(r) <= cut end
local Y    = function(r) return star[r] and 1 or 0 end
local rate = function(rs) return ezr.adds(ezr.map(rs, Y)).mu end

local cols = ezr.copy(tbl.cols.x); ezr.push(cols, age)

local rows, rule = tbl.rows, {}
print(("%-3s %-28s %6s %8s"):format("#", "condition", "n", "stars%"))
for step = 1, 3 do
  local best = ezr.least()
  for _, c in ipairs(cols) do tbl:cuts(rows, c, Y, ezr.Num, best) end
  local b = best()
  if not b then break end
  local c = tbl.cols.all[b[2]]
  local yes, no = tbl:divide(rows, c, b[3])
  if rate(yes) >= rate(no) then
    ezr.push(rule, {c.name, "<=", b[3]}); rows = yes
  else            -- "> v" becomes ">= smallest value on that side"
    local lo = math.huge
    for _, r in ipairs(no) do lo = math.min(lo, r[c.at]) end
    ezr.push(rule, {c.name, ">=", lo}); rows = no end
  local k = rule[#rule]
  print(("%-3d %-28s %6d %8.1f"):format(step,
        k[1] .. " " .. k[2] .. " " .. ezr.show(k[3]), #rows, 100 * rate(rows)))
  if rate(rows) == 1 then break end
end

-- check the rule by hand on every player, as a scout would
local idx = {}
for _, c in ipairs(tbl.cols.all) do idx[c.name] = c.at end
local function holds(r)
  for _, k in ipairs(rule) do
    local v = r[idx[k[1]]]
    if k[2] == "<=" and not (v <= k[3]) then return false end
    if k[2] == ">=" and not (v >= k[3]) then return false end end
  return true end

local tp, fp, nstar = 0, 0, 0
for _, r in ipairs(tbl.rows) do
  if star[r] then nstar = nstar + 1 end
  if holds(r) then
    if star[r] then tp = tp + 1 else fp = fp + 1 end end end
print(("stars: %d of %d (base rate %.1f%%)"):format(nstar, #tbl.rows,
      100 * nstar / #tbl.rows))
print(("rule picks %d players: precision %.1f%%  recall %.1f%%"):format(
      tp + fp, 100 * tp / math.max(1, tp + fp), 100 * tp / math.max(1, nstar)))

local parts = {}
for _, k in ipairs(rule) do
  parts[#parts+1] = ('["%s", "%s", %s]'):format(k[1], k[2], tostring(k[3])) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
