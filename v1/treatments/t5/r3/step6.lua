-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
--
-- What is a "future star"? Following steps 1 and 4, a star is a player
-- whose distance to heaven (d2h) over the goals OVR+ (maximize) and
-- Age- (minimize) is in the best 10% of the pool. That means a high
-- rating for his age.
--
-- The rule must be usable by hand:
--   * at most 3 conditions, and all of them must hold;
--   * each condition is "column <= number" or "column >= number";
--   * Age- may be used, OVR+ may not (that would be cheating);
--   * thresholds are whole numbers, taken from the data's quantiles.
--
-- Method: beam search (width 10, depth 3) over candidate conditions.
-- Each candidate rule is scored by F1 on a training split, which
-- balances precision ("if the rule fires, is he a star?") against
-- recall ("how many stars does the rule catch?"). Each extra condition
-- costs a small penalty, so shorter rules win ties. The chosen rule
-- is then checked on held-out players it never saw.

local ezr = require"ezr"

local FILE    = "../../../data/fifa1000.csv"
local TOP     = 0.10   -- best 10% by d2h = "star"
local BEAM    = 10
local DEPTH   = 3
local MINSUP  = 10     -- a rule must fire on at least this many train rows
local PENALTY = 0.01   -- per condition, so simpler rules win ties

-- load -------------------------------------------------------------
local header, rows = nil, {}
for r in ezr.csv(FILE) do
  if header then rows[#rows + 1] = r else header = r end end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end
rows = tbl.rows

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

-- label stars ------------------------------------------------------
local N = #rows
local d2h = {}
for j, r in ipairs(rows) do d2h[j] = tbl:disty(r) end
local sortedD = ezr.sorted(d2h)
local dcut = sortedD[math.max(1, math.ceil(TOP * N))]
local star, nstar = {}, 0
for j = 1, N do
  star[j] = d2h[j] <= dcut
  if star[j] then nstar = nstar + 1 end end

-- train / test split -------------------------------------------------
ezr.srand(ezr.the.seed)
local idx = {}
for j = 1, N do idx[j] = j end
idx = ezr.shuffle(idx)
local ntrain = math.floor(0.7 * N)
local train, test = ezr.slice(idx, 1, ntrain), ezr.slice(idx, ntrain + 1)

-- candidate conditions ------------------------------------------------
local cols = {}
for _, c in ipairs(tbl.cols.x) do cols[#cols + 1] = c end
cols[#cols + 1] = age                       -- Age- allowed, OVR+ not

local conds = {}   -- {col=, op=, v=, hold={bool per row}}
for ci, c in ipairs(cols) do
  local vals = {}
  for _, r in ipairs(rows) do
    if type(r[c.at]) == "number" then vals[#vals + 1] = r[c.at] end end
  table.sort(vals)
  if #vals > 0 then
    local seen = {}
    for q = 5, 95, 5 do
      local v = math.floor(vals[math.max(1, math.ceil(q / 100 * #vals))] + 0.5)
      if not seen[v] then
        seen[v] = true
        for _, op in ipairs({"<=", ">="}) do
          local hold = {}
          for j, r in ipairs(rows) do
            local x = r[c.at]
            hold[j] = type(x) == "number" and
                      ((op == "<=" and x <= v) or (op == ">=" and x >= v))
          end
          conds[#conds + 1] = {col = c, ci = ci, op = op, v = v, hold = hold}
        end end end end end

-- scoring -----------------------------------------------------------
local function counts(mask, set)
  local tp, fp = 0, 0
  for _, j in ipairs(set) do
    if mask[j] then
      if star[j] then tp = tp + 1 else fp = fp + 1 end end end
  local pos = 0
  for _, j in ipairs(set) do if star[j] then pos = pos + 1 end end
  return tp, fp, pos end

local function f1(tp, fp, pos)
  if tp == 0 then return 0 end
  local p, r = tp / (tp + fp), tp / pos
  return 2 * p * r / (p + r) end

local trainPos = 0
for _, j in ipairs(train) do if star[j] then trainPos = trainPos + 1 end end

-- beam search ---------------------------------------------------------
local allTrue = {}
for j = 1, N do allTrue[j] = true end
local beam = {{conds = {}, mask = allTrue}}
local best = nil

for depth = 1, DEPTH do
  local cands, keyseen = {}, {}
  for _, b in ipairs(beam) do
    local used = {}
    for _, k in ipairs(b.conds) do used[conds[k].ci] = true end
    for k, cd in ipairs(conds) do
      if not used[cd.ci] then
        local tp, fp = 0, 0
        for _, j in ipairs(train) do
          if b.mask[j] and cd.hold[j] then
            if star[j] then tp = tp + 1 else fp = fp + 1 end end end
        if tp + fp >= MINSUP then
          local ks = {}
          for _, q in ipairs(b.conds) do ks[#ks + 1] = q end
          ks[#ks + 1] = k
          table.sort(ks)
          local key = table.concat(ks, ",")
          if not keyseen[key] then
            keyseen[key] = true
            cands[#cands + 1] = {
              conds = ks, parent = b, add = k,
              f = f1(tp, fp, trainPos) - PENALTY * #ks } end end end end end
  table.sort(cands, function(a, b)
    if a.f == b.f then return #a.conds < #b.conds end
    return a.f > b.f end)
  beam = {}
  for i = 1, math.min(BEAM, #cands) do
    local c = cands[i]
    local mask, h = {}, conds[c.add].hold
    for j = 1, N do mask[j] = c.parent.mask[j] and h[j] end
    c.mask = mask
    beam[#beam + 1] = c
    if best == nil or c.f > best.f then best = c end end
  if #beam == 0 then break end
end

-- order the rule: Age first (scouts read it first), then by column name
local rule = {}
for _, k in ipairs(best.conds) do rule[#rule + 1] = conds[k] end
table.sort(rule, function(a, b)
  if (a.col == age) ~= (b.col == age) then return a.col == age end
  return a.col.name < b.col.name end)

-- report ------------------------------------------------------------
local function describe(set, label)
  local tp, fp, pos = counts(best.mask, set)
  local fired = tp + fp
  print(("%-10s n=%4d stars=%3d (base rate %4.1f%%)  fired=%4d  " ..
         "precision %5.1f%%  recall %5.1f%%"):format(
    label, #set, pos, 100 * pos / math.max(1, #set), fired,
    100 * tp / math.max(1, fired), 100 * tp / math.max(1, pos)))
end

print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  N, ovr:mid(), ovr:div(), age:mid(), age:div()))
print(("star = best %d%% by d2h (high OVR for age): %d players, d2h <= %.3f")
  :format(math.floor(TOP * 100 + 0.5), nstar, dcut))
print(("searched %d candidate conditions over %d columns (OVR+ excluded)")
  :format(#conds, #cols))
print("")
print("Rule of thumb: a report is a likely future star if ALL hold:")
for _, c in ipairs(rule) do
  print(("   %s %s %d"):format(c.col.name, c.op, c.v)) end
print("")

local all = {}
for j = 1, N do all[j] = j end
describe(train, "train")
describe(test,  "test")
describe(all,   "all")
print("")

-- a few examples the rule catches
print("Examples the rule picks (all data, best d2h first):")
local hits = {}
for j = 1, N do if best.mask[j] then hits[#hits + 1] = j end end
hits = ezr.keysort(hits, function(j) return d2h[j] end)
print(("%6s %5s %5s %7s  %s"):format("row", "OVR", "Age", "d2h", "star?"))
for i = 1, math.min(8, #hits) do
  local j = hits[i]
  print(("%6d %5d %5d %7.3f  %s"):format(
    j - 1, rows[j][ovr.at], rows[j][age.at], d2h[j],
    star[j] and "yes" or "no")) end
print("")
print("Apply by hand: check each condition on the new report; if all")
print("hold, he is worth a closer look as a future star.")

local parts = {}
for _, c in ipairs(rule) do
  parts[#parts + 1] = ('["%s", "%s", %d]'):format(c.col.name, c.op, c.v) end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
