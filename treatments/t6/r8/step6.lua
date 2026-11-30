-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- A "future star" means what it meant in steps 1 and 4 (good AND young).
-- Reuses step 4 (which reuses step 1): run it quietly, keep its table and its
-- 50 resampled trees, then find the rule of at most 3 conditions that best
-- picks out the players those trees put in the top 10%. No extra labels.
package.path = (arg[0]:gsub("[^/\\]*$", "")) .. "?.lua;" .. package.path
local ezr = require"ezr"

local Tree, say, tbl, trees = ezr.Tree, print, nil, {}
ezr.Tree = function(t, ...)
  tbl = tbl or t
  return ezr.push(trees, Tree(t, ...)) end
print = function() end
require"step4"
print, ezr.Tree = say, Tree

local bagged = ezr.slice(trees, #trees - 49) -- step 4's ensemble
local function guess(row)
  return ezr.sum(bagged, function(t) return t:leaf(tbl, row) end) / #bagged end

local rows = tbl.rows
local score = ezr.map(rows, guess)
local bar = ezr.sorted(score)[math.floor(0.10 * #score)]
local star, stars, all = {}, 0, {}
for i = 1, #rows do
  all[i] = i
  star[i] = score[i] <= bar
  if star[i] then stars = stars + 1 end end

local function holds(r, c)
  local v = r[c.at]
  if v == "?" then return false end
  if c.op == "<=" then return v <= c.v end
  return v >= c.v end

-- Candidate conditions: each free column cut at every 5th percentile.
local conds = {}
for _, col in ipairs(tbl.cols.x) do
  local vs = {}
  for _, r in ipairs(rows) do
    if r[col.at] ~= "?" then ezr.push(vs, r[col.at]) end end
  table.sort(vs)
  local seen = {}
  for q = 1, 19 do
    local v = math.floor(vs[math.max(1, math.floor(q * #vs / 20))])
    if not seen[v] then
      seen[v] = true
      for _, op in ipairs{">=", "<="} do
        local c = {at = col.at, name = col.name, op = op, v = v, ok = {}}
        for i, r in ipairs(rows) do c.ok[i] = holds(r, c) end
        ezr.push(conds, c) end end end end

-- Beam search. Quality is F1: finds many stars, with few false alarms.
local beam = {{f1 = 0, rule = {}, ids = all}}
local best = beam[1]
for size = 1, 3 do
  local found, done = {}, {}
  for _, b in ipairs(beam) do
    for k, c in ipairs(conds) do
      local n, hit = 0, 0
      for _, i in ipairs(b.ids) do
        if c.ok[i] then
          n = n + 1
          if star[i] then hit = hit + 1 end end end
      local used = {k}
      local fresh = true
      for _, old in ipairs(b.rule) do
        ezr.push(used, old.k)
        if old.c.at == c.at and old.c.op == c.op then fresh = false end end
      table.sort(used)
      local key = table.concat(used, ",")
      if fresh and hit > 0 and not done[key] then
        done[key] = true
        ezr.push(found, {f1 = 2 * hit / (n + stars), from = b, k = k}) end end end
  found = ezr.slice(ezr.keysort(found, function(s) return -s.f1 end), 1, 12)
  beam = {}
  for _, s in ipairs(found) do
    local c, rule, ids = conds[s.k], ezr.copy(s.from.rule), {}
    ezr.push(rule, {k = s.k, c = c})
    for _, i in ipairs(s.from.ids) do
      if c.ok[i] then ezr.push(ids, i) end end
    ezr.push(beam, {f1 = s.f1, rule = rule, ids = ids}) end
  -- a longer rule must earn its extra condition
  if beam[1] and beam[1].f1 > best.f1 + 0.01 then best = beam[1] end end

local hit = 0
for _, i in ipairs(best.ids) do
  if star[i] then hit = hit + 1 end end

print(("Labels bought: %d of 50 (all via step 1, none extra)\n")
      :format(require"oracle".spent()))
print("Rule of thumb: look for a future star when ALL of these hold:")
local json = {}
for _, s in ipairs(best.rule) do
  local c = s.c
  print(("  %s %s %d"):format(c.name, c.op, c.v))
  ezr.push(json, ('["%s", "%s", %d]'):format(c.name, c.op, c.v)) end

print(("\nAgainst the model's guesses for all %d players:"):format(#rows))
print(("  the rule flags %d players; %d of them are in the model's top %d")
      :format(#best.ids, hit, stars))
print(("  precision %.0f%%, stars found %.0f%%")
      :format(100 * hit / #best.ids, 100 * hit / stars))

-- Check against the real labels that step 1 bought.
local ovr, age = tbl.cols.y[1].at, tbl.cols.y[2].at
local yes, no = {ovr = ezr.Num(), age = ezr.Num()}, {ovr = ezr.Num(), age = ezr.Num()}
for _, r in ipairs(rows) do
  if r[ovr] ~= "?" then
    local match = true
    for _, s in ipairs(best.rule) do match = match and holds(r, s.c) end
    local group = match and yes or no
    group.ovr:add(r[ovr])
    group.age:add(r[age]) end end
print("\nReal labels (players bought in step 1):")
for _, g in ipairs{{"match the rule", yes}, {"do not match", no}} do
  print(("  %-15s %2d players, average OVR %.1f, age %.1f")
        :format(g[1], g[2].ovr.n, g[2].ovr.mu, g[2].age.mu)) end
print("\nCaution: this is a screening aid, fitted to model guesses from a small,")
print("non-random set of labels. It is not an independent test of the rule.")

print('{"rule": [' .. table.concat(json, ", ") .. ']}')
