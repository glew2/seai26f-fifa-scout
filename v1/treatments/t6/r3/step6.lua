-- step6.lua: "Give me a simple rule of thumb for spotting a future star"
-- "Future star" means the same thing as in step1: a small distance to
-- heaven over the goals (OVR+ high, Age- low). Greedy rule search: up to
-- 3 times, add the one condition "column <= v" or "column >= v" whose
-- matching players have the lowest mean d2h. Each condition must keep at
-- least MIN players and must improve the mean. Candidate columns are the
-- x stats plus Age-. OVR+ is never used.
-- (Earlier steps run and print when required, so this uses ezr directly.)
local ezr = require"ezr"

local MIN = 30   -- each condition must still match at least this many players

local tbl = ezr.Tbl(ezr.csv("../../../data/fifa1000.csv"))

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

local d = {}   -- cached d2h per row
for _, r in ipairs(tbl.rows) do d[r] = tbl:disty(r) end
local function mean(rows, f)
  return ezr.sum(rows, f or function(r) return d[r] end) / #rows end
local function holds(r, op, v)
  if op == "<=" then return r[op == "<=" and 0 or 0] == nil and false end end
holds = function(r, at, op, v)
  if op == "<=" then return r[at] <= v else return r[at] >= v end end

local cands = ezr.copy(tbl.cols.x); ezr.push(cands, age)

local rule, rows, used = {}, tbl.rows, {}
for _ = 1, 3 do
  local best = ezr.least()
  for _, c in ipairs(cands) do
    if not used[c] then
      local seen, vals = {}, {}
      for _, r in ipairs(rows) do
        if not seen[r[c.at]] then seen[r[c.at]] = true; ezr.push(vals, r[c.at]) end end
      for _, v in ipairs(ezr.sorted(vals)) do
        for _, op in ipairs{"<=", ">="} do
          local sub = {}
          for _, r in ipairs(rows) do
            if holds(r, c.at, op, v) then sub[#sub + 1] = r end end
          if #sub >= MIN and #sub < #rows then
            best{mean(sub), c, op, v, sub} end end end end end
  local b = best()
  if not b or b[1] >= mean(rows) then break end
  used[b[2]] = true
  ezr.push(rule, {b[2], b[3], b[4]})
  rows = b[5] end

local function report(label, rs)
  print(("%-22s %5d %7.2f %7.2f %7.3f"):format(label, #rs,
    mean(rs, function(r) return r[ovr.at] end),
    mean(rs, function(r) return r[age.at] end), mean(rs))) end

print("rule (all must hold):")
for _, c in ipairs(rule) do
  print(("  %s %s %s"):format(c[1].name, c[2], ezr.show(c[3]))) end
print(("%-22s %5s %7s %7s %7s"):format("", "n", "OVR", "Age", "d2h"))
report("all players", tbl.rows)
report("players matching rule", rows)

local js = {}
for _, c in ipairs(rule) do
  js[#js + 1] = ('["%s", "%s", %s]'):format(c[1].name, c[2], tostring(c[3])) end
print('{"rule": [' .. table.concat(js, ", ") .. ']}')
