-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A "future star" is a player in the best 10% by distance to heaven
-- (ezr disty over OVR+ high and Age- young).
-- The rule is easy to apply by hand: at most 3 conditions that must
-- all hold, each of the form "column <= number" or "column >= number".
-- It may use Age- and any stat, but never OVR+.
-- Method:
--   (1) candidate conditions are whole-number thresholds at the
--       10%..90% quantiles of each column, in both directions;
--   (2) a beam search over the training 2/3 of the data adds one
--       condition at a time and scores each rule by F1 at catching
--       stars (min support of 10 players);
--   (3) the chosen rule is checked on the held-out 1/3, then on all.
local ezr = require"ezr"

local FILE   = "../../../data/fifa1000.csv"
local TOP    = 0.10   -- stars = best 10% by d2h
local BEAM   = 12
local MAXC   = 3
local MINSUP = 10

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(FILE))
local rows = tbl.rows
local N = #rows

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing OVR+ or Age- column")

-- who is a star?
local Y = tbl:Y()
local ds = ezr.sorted(ezr.map(rows, Y))
local starCut = ds[math.max(1, math.floor(N * TOP))]
local star = {}
local nstars = 0
for j, r in ipairs(rows) do
  star[j] = Y(r) <= starCut
  if star[j] then nstars = nstars + 1 end end

-- columns a rule may use: all x columns plus Age- (never OVR+)
local usable = {}
for _, c in ipairs(tbl.cols.x) do
  if c.name ~= "OVR+" and c.mu then usable[#usable + 1] = c end end
usable[#usable + 1] = age

-- candidate conditions
local conds, seenc = {}, {}
for _, c in ipairs(usable) do
  local vals = {}
  for _, r in ipairs(rows) do
    if r[c.at] ~= "?" then vals[#vals + 1] = r[c.at] end end
  table.sort(vals)
  for q = 1, 9 do
    local v = math.floor(vals[math.max(1, math.floor(#vals * q / 10))] + 0.5)
    for _, op in ipairs{"<=", ">="} do
      local key = c.name .. op .. v
      if not seenc[key] then
        seenc[key] = true
        local hits = {}
        for j, r in ipairs(rows) do
          local x = r[c.at]
          if x == "?" then hits[j] = false
          elseif op == "<=" then hits[j] = x <= v
          else hits[j] = x >= v end end
        conds[#conds + 1] = {col=c, op=op, v=v, hits=hits, key=key} end end end end

-- train/test split
local order = {}
for j = 1, N do order[j] = j end
order = ezr.shuffle(order)
local ntrain = math.floor(N * 2 / 3)
local train, test = {}, {}
for k, j in ipairs(order) do
  if k <= ntrain then train[#train + 1] = j else test[#test + 1] = j end end

local function starsIn(idx)
  local n = 0
  for _, j in ipairs(idx) do if star[j] then n = n + 1 end end
  return n end

local trainStars = starsIn(train)

local function filter(idx, cond)
  local out = {}
  for _, j in ipairs(idx) do if cond.hits[j] then out[#out + 1] = j end end
  return out end

local function f1(tp, n, pos)
  if n == 0 or pos == 0 then return 0 end
  return 2 * tp / (n + pos) end

-- beam search
local beam = {{conds={}, idx=train}}
local best = nil
for depth = 1, MAXC do
  local cands, seenr = {}, {}
  for _, rule in ipairs(beam) do
    local used = {}
    for _, c in ipairs(rule.conds) do used[c.col.at] = true end
    for _, c in ipairs(conds) do
      if not used[c.col.at] then
        local idx = filter(rule.idx, c)
        if #idx >= MINSUP then
          local cs = {}
          for _, x in ipairs(rule.conds) do cs[#cs + 1] = x end
          cs[#cs + 1] = c
          local ks = ezr.sorted(ezr.map(cs, function(x) return x.key end))
          local key = table.concat(ks, "&")
          if not seenr[key] then
            seenr[key] = true
            local tp = starsIn(idx)
            cands[#cands + 1] = {conds=cs, idx=idx, tp=tp,
                                 score=f1(tp, #idx, trainStars)} end end end end end
  if #cands == 0 then break end
  cands = ezr.keysort(cands, function(r) return -r.score end)
  beam = ezr.slice(cands, 1, BEAM)
  -- a longer rule must earn its extra condition
  if not best or beam[1].score > best.score + 0.005 then best = beam[1] end
end
assert(best, "no rule found")

-- order conditions: Age- first, then by column name
local rule = ezr.keysort(best.conds, function(c)
  return (c.col == age and "0" or "1") .. c.col.name end)

local function evalOn(idx)
  local hit = idx
  for _, c in ipairs(rule) do hit = filter(hit, c) end
  local tp, pos = starsIn(hit), starsIn(idx)
  return #hit, tp, pos end

local function report(name, idx)
  local n, tp, pos = evalOn(idx)
  local prec = n > 0 and 100 * tp / n or 0
  local rec  = pos > 0 and 100 * tp / pos or 0
  local base = 100 * pos / #idx
  print(("%-8s %6d %7d %6d %8.1f%% %7.1f%% %6.1f%% %6.1fx"):format(
    name, #idx, n, tp, prec, rec, base, base > 0 and prec / base or 0)) end

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  N, ovr.mu, ovr:div(), age.mu, age:div()))
print(("future star = best %d%% by d2h (high OVR+, young Age-): d2h <= %.3f, %d players"):format(
  math.floor(TOP * 100 + 0.5), starCut, nstars))
print(("searched %d candidate conditions over %d columns (OVR+ excluded)"):format(
  #conds, #usable))
print("")
print("Rule of thumb (all must hold):")
for k, c in ipairs(rule) do
  print(("  %d. %s %s %s"):format(k, c.col.name, c.op, ezr.show(c.v))) end
print("")
print(("%-8s %6s %7s %6s %9s %8s %7s %7s"):format(
  "data", "n", "flagged", "stars", "precision", "recall", "base", "lift"))
report("train", train)
report("test", test)
local all = {}
for j = 1, N do all[j] = j end
report("all", all)
print("")
print("Note: precision = % of flagged players who are stars; recall = % of stars")
print("      caught; base = star rate overall; lift = precision / base.")

-- a few examples of stars the rule catches
local _, _, _ = evalOn(all)
local caught = all
for _, c in ipairs(rule) do caught = filter(caught, c) end
caught = ezr.keysort(caught, function(j) return Y(rows[j]) end)
print("")
print("Top flagged players (row, OVR, Age, star?):")
for k = 1, math.min(5, #caught) do
  local j = caught[k]
  print(("  row %4d  OVR %3s  Age %3s  %s"):format(j - 1,
    ezr.show(rows[j][ovr.at]), ezr.show(rows[j][age.at]),
    star[j] and "star" or "-")) end

local parts = {}
for _, c in ipairs(rule) do
  parts[#parts + 1] = ('["%s", "%s", %s]'):format(c.col.name, c.op, ezr.show(c.v)) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
