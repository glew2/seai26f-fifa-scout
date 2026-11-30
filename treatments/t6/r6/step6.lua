-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- "Star" = the best fifth by d2h (high OVR+, low Age-, as in step1). Learn a rule
-- of at most 3 conditions from 40 random players, then spend the last 10 labels
-- checking it on players it has not seen.
-- (Earlier steps are scripts with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

local lab = ezr.some(tbl.rows, 40)
for _, row in ipairs(lab) do tbl:label(row) end
local ranked = ezr.keysort(lab, tbl:Y())
local nStars = 8
local bar = tbl:disty(ranked[nStars])
local star = {}
for _, row in ipairs(ranked) do star[row] = tbl:disty(row) <= bar end

local function passes(row, c)
  local v = row[c.at]
  if v == "?" then return false end
  if c.op == "<=" then return v <= c.v end
  return v >= c.v end

local function matching(rows, conds)
  local out = {}
  for _, row in ipairs(rows) do
    local ok = true
    for _, c in ipairs(conds) do ok = ok and passes(row, c) end
    if ok then ezr.push(out, row) end end
  return out end

-- Candidate cuts: the deciles of each free column over all players
local cuts = {}
for _, col in ipairs(tbl.cols.x) do
  local vs = {}
  for _, row in ipairs(tbl.rows) do
    if row[col.at] ~= "?" then ezr.push(vs, row[col.at]) end end
  table.sort(vs)
  local used = {}
  for d = 1, 9 do
    local v = vs[math.ceil(d * #vs / 10)]
    if v and not used[v] then
      used[v] = true
      for _, op in ipairs{"<=", ">="} do
        ezr.push(cuts, {at=col.at, name=col.name, op=op, v=v}) end end end end

-- Beam search; a rule's score is its F1 at picking out the stars
local best = {score=0, conds={}}
local beam = {best}
for _ = 1, 3 do
  local grown = {}
  for _, rule in ipairs(beam) do
    for _, cut in ipairs(cuts) do
      local conds = ezr.copy(rule.conds)
      ezr.push(conds, cut)
      local got, hits = matching(lab, conds), 0
      for _, row in ipairs(got) do
        if star[row] then hits = hits + 1 end end
      if hits >= 3 then
        ezr.push(grown, {conds=conds, score=2 * hits / (#got + nStars)}) end end end
  grown = ezr.keysort(grown, function(r) return -r.score end)
  beam = ezr.slice(grown, 1, 20)
  -- a longer rule must be strictly better to replace a shorter one
  if beam[1] and beam[1].score > best.score then best = beam[1] end end

local function report(name, rows)
  local o, a, hits = ezr.Num(), ezr.Num(), 0
  for _, row in ipairs(rows) do
    tbl:label(row)
    o:add(row[ovr.at])
    a:add(row[age.at])
    if tbl:disty(row) <= bar then hits = hits + 1 end end
  print(("%-28s %3d players, %3d stars, mean OVR %.1f, mean age %.1f")
        :format(name, #rows, hits, o:mid(), a:mid())) end

-- Freeze the learning-set results before any more labels shift the d2h scale
local learned = matching(lab, best.conds)
local seen = {}
for _, row in ipairs(lab) do seen[row] = true end
local all = matching(tbl.rows, best.conds)
local unseen = {}
for _, row in ipairs(all) do
  if not seen[row] then ezr.push(unseen, row) end end

print("Rule of thumb for a future star (all must hold):")
local json = {}
for _, c in ipairs(best.conds) do
  print(("   %s %s %.10g"):format(c.name, c.op, c.v))
  ezr.push(json, ('["%s", "%s", %.10g]'):format(c.name, c.op, c.v)) end
print(("\nThe rule matches %d of all %d players.\n"):format(#all, #tbl.rows))

report("Learning set, everyone", lab)
report("Learning set, rule matches", learned)
local check = ezr.some(unseen, 10)
if #check > 0 then report("Fresh check, rule matches", check) end

print(("\n%d labels spent. Learning-set results flatter the rule; trust the fresh check more.")
      :format(oracle.spent()))
print("About 1 in 5 random players counts as a star here, for comparison.")
print('{"rule": [' .. table.concat(json, ", ") .. ']}')
