-- step5.lua: "Why are the low-rated players low-rated?"
-- Reuses step 3: run it quietly and keep its table and the 50 outfield players
-- it labelled. No further labels are bought here. Then see which skills the
-- lowest-rated third lacks most, compared with the other labelled players.
package.path = (arg[0]:gsub("[^/\\]*$", "")) .. "?.lua;" .. package.path
local ezr = require"ezr"

local Tbl, say, tbl = ezr.Tbl, print, nil
ezr.Tbl = function(...)
  tbl = Tbl(...)
  return tbl end
print = function() end
require"step3"
print, ezr.Tbl = say, Tbl

local OVR = tbl.cols.y[1].at
local lab = {}
for _, r in ipairs(tbl.rows) do
  if r[OVR] ~= "?" then ezr.push(lab, r) end end
lab = ezr.keysort(lab, function(r) return r[OVR] end)

local n = math.floor(#lab / 3)
local low, rest = ezr.slice(lab, 1, n), ezr.slice(lab, n + 1)

local function values(rows, at)
  local out = {}
  for _, r in ipairs(rows) do
    if r[at] ~= "?" then ezr.push(out, r[at]) end end
  return out end

-- Blame = how far the low group falls short, in standard deviations.
-- GK columns are skipped, since these are all outfield players.
local blame = {}
for _, c in ipairs(tbl.cols.x) do
  if not c.name:find"^GK " then
    local a, b = values(low, c.at), values(rest, c.at)
    local lo, hi = ezr.adds(a).mu, ezr.adds(b).mu
    if lo < hi then
      ezr.push(blame, {name = c.name, lo = lo, hi = hi,
                       gap = ezr.cohen(a, b)}) end end end
blame = ezr.keysort(blame, function(s) return -s.gap end)

local function ovr(rows) return ezr.adds(values(rows, OVR)).mu end

print(("Labels bought: %d of 50 (outfield players only, via step 3)")
      :format(require"oracle".spent()))
print(("Low-rated: %d players, average OVR %.1f"):format(#low, ovr(low)))
print(("The rest:  %d players, average OVR %.1f\n"):format(#rest, ovr(rest)))
print("Where the low-rated players fall furthest short:")
print(("%-20s %9s %9s %9s"):format("column", "low avg", "rest avg", "gap (sd)"))
for _, s in ipairs(ezr.slice(blame, 1, 10)) do
  print(("%-20s %9.1f %9.1f %9.2f"):format(s.name, s.lo, s.hi, s.gap)) end

local names = ezr.map(ezr.slice(blame, 1, 3), "name" ) 
names = {}
for _, s in ipairs(ezr.slice(blame, 1, 3)) do ezr.push(names, s.name) end

print(("\nAnswer: low-rated players are mostly held back by %s.")
      :format(table.concat(names, ", ")))
print("These are associations in a small sample, not proof of cause.")
print('{"stats": ["' .. table.concat(names, '", "') .. '"]}')
