-- step8.lua: "Which one stat should this youngster work on to raise his
-- rating the most?"
-- Buy OVR+ for 50 random players and guess OVR+ as the inverse-distance-
-- weighted mean of the K nearest labelled players. Both steps follow
-- step2's recipe. For each youngster, raise one free column at a time by
-- one pool standard deviation, capped at the pool maximum, and re-guess
-- OVR+. The advice is the column whose raise lifts the guess the most.
-- The youngster himself is left out of the neighbour pool, as in step2's
-- leave-one-out check. Earlier steps are scripts that spend labels when
-- they run, so this file repeats their recipe instead of requiring them.
-- Total spend: 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, BUDGET, K = "../../../data/scout1000.csv", 50, 5
local KIDS = {8, 263, 311, 398, 433, 443, 466, 477, 501, 899}

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
local ovr = tbl.cols.y[1]

-- 1. buy OVR+ for a random sample of the pool (as in step2)
ezr.srand(ezr.the.seed)
local lab = {}
for _, r in ipairs(ezr.some(rows, BUDGET)) do
  r[ovr.at] = oracle.label(idx[r])["OVR+"]
  ezr.push(lab, r) end

-- 2. guess = inverse-distance-weighted mean of K nearest labels (step2)
local function guess(r, pool)
  local near = ezr.slice(ezr.keysort(pool,
                 function(z) return tbl:distx(r, z) end), 1, K)
  local w, s = 0, 0
  for _, z in ipairs(near) do
    local d = 1 / (tbl:distx(r, z) + 1e-6)
    w, s = w + d, s + d * z[ovr.at] end
  return s / w end

-- pool maximum of each free column (a stat cannot be raised past it)
local hi = {}
for _, c in ipairs(tbl.cols.x) do
  for _, r in ipairs(rows) do
    local v = r[c.at]
    if v ~= "?" and (hi[c.at] == nil or v > hi[c.at]) then hi[c.at] = v end end end

-- 3. per youngster: which single raise lifts the guessed OVR+ most?
print(("labels spent: %d"):format(oracle.spent()))
print(("\n%5s %7s  %-20s %6s %6s %7s"):format(
  "row", "OVR+?", "work on", "now", "to", "gain"))
local out = {}
for _, i in ipairs(KIDS) do
  local r = rows[i + 1]
  local pool = {}
  for _, z in ipairs(lab) do if z ~= r then ezr.push(pool, z) end end
  local base, best = guess(r, pool), nil
  for _, c in ipairs(tbl.cols.x) do
    local v = r[c.at]
    if v ~= "?" then
      local up = math.min(v + c:div(), hi[c.at])
      if up > v then
        local r2 = ezr.copy(r); r2[c.at] = up
        local gain = guess(r2, pool) - base
        if not best or gain > best.gain then
          best = {gain=gain, name=c.name, v=v, up=up} end end end end
  ezr.push(out, ('"%d": "%s"'):format(i, best.name))
  print(("%5d %7.1f  %-20s %6s %6s %7.2f"):format(
    i, base, best.name, ezr.show(best.v), ezr.show(best.up), best.gain)) end

print('{"advice": {' .. table.concat(out, ", ") .. '}}')
