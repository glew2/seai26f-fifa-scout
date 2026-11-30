-- step9.lua: "Spot a player whose stats look like a data entry error"
-- A stat is suspect when it is far from what the 10 most similar scout players
-- have. Each gap is measured against the usual gap for that column, and a report
-- scores as badly as its worst stat. Only free columns are used: no labels.
-- (Earlier steps are scripts with no functions to call, so we reuse ezr.)
local ezr = require"ezr"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local reports = ezr.Tbl(ezr.csv("../../../data/suspect_reports.csv"))

-- For each numeric cell of a row: what do its nearest scout players have there?
local function expected(row)
  local clean = {}
  for i, v in ipairs(row) do clean[i] = type(v) == "number" and v or "?" end
  local pool = {}
  for _, r in ipairs(tbl.rows) do
    if r ~= row then ezr.push(pool, r) end end
  local near = ezr.slice(ezr.keysort(pool, function(r)
    return tbl:distx(clean, r) end), 1, 10)
  local out = {}
  for _, c in ipairs(tbl.cols.x) do
    local vs = {}
    for _, r in ipairs(near) do
      if r[c.at] ~= "?" then ezr.push(vs, r[c.at]) end end
    table.sort(vs)
    if #vs > 0 then
      out[c.at] = (vs[math.floor((#vs + 1) / 2)] + vs[math.ceil((#vs + 1) / 2)]) / 2 end end
  return out end

-- The usual gap per column, learned from a sample of the scout players
local sample, guesses, usual = ezr.some(tbl.rows, 150), {}, {}
for i, row in ipairs(sample) do guesses[i] = expected(row) end
for _, c in ipairs(tbl.cols.x) do
  local gaps = ezr.Num()
  for i, row in ipairs(sample) do
    local want = guesses[i][c.at]
    if row[c.at] ~= "?" and want then gaps:add(math.abs(row[c.at] - want)) end end
  -- the floor stops very predictable columns from overreacting to small gaps
  local floor = (c.name == "Weak foot" or c.name == "Skill moves") and 0.5 or 2
  usual[c.at] = math.max(floor, math.sqrt(gaps:mid()^2 + gaps:div()^2)) end

local function worst(row, want)
  local top = {score=0, name="-", value="-", want="-"}
  for _, c in ipairs(tbl.cols.x) do
    local v, w, score = row[c.at], want[c.at], 0
    local limit = (c.name == "Weak foot" or c.name == "Skill moves") and 5 or 99
    if v ~= "?" then
      if type(v) ~= "number" or v < 1 or v > limit then
        score = 1000 -- impossible value
      elseif w then
        score = math.abs(v - w) / usual[c.at] end end
    if score > top.score then
      top = {score=score, name=c.name, value=tostring(v), want=w or "?"} end end
  return top end

-- The bar: only 2% of the sampled scout players look stranger than this
local normal = {}
for i, row in ipairs(sample) do normal[i] = worst(row, guesses[i]).score end
table.sort(normal)
local bar = normal[math.ceil(0.98 * #normal)]

local found = {}
for n, row in ipairs(reports.rows) do
  local w = worst(row, expected(row))
  w.row = n - 1
  ezr.push(found, w) end
found = ezr.keysort(found, function(w) return -w.score end)

print("Reports that look most like data entry errors (no labels spent)")
print(("Suspicion = gap from similar players, in usual gaps. Bar: %.1f\n"):format(bar))
print("  row  column                  value  similar players  suspicion")
local picks = {}
for _, w in ipairs(ezr.slice(found, 1, 10)) do
  local flag = w.score > bar
  if flag then ezr.push(picks, w.row) end
  print(("%5d  %-20s %8s %16s %10.1f  %s"):format(
    w.row, w.name, w.value, tostring(ezr.show(w.want)), w.score,
    flag and "SUSPECT" or "within normal range")) end

print("\nThese are oddities worth checking against the source, not proven errors.")
print('{"suspects": [' .. table.concat(picks, ", ") .. ']}')
