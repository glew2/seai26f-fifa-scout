-- step10.lua: "Does our scouting method beat just picking players at random?"
-- A fair race: step1's method and plain random picking each get 25 labels
-- (the 50-label budget split in two), and each puts forward its 10 best.
local ezr    = require"ezr"
local oracle = require"oracle"

-- 1. run step1 quietly on half its budget (same code, smaller numbers),
--    noting its locals each time it prints
local f = assert(io.open("step1.lua"))
local src = f:read("*a")
f:close()
src = src:gsub("acquirer%(30%)", "acquirer(15)"):gsub("%f[%d]50%f[%D]", "25")

local s, say = {}, print
print = function()
  local i = 1
  while true do
    local k, v = debug.getlocal(2, i)
    if not k then break end
    s[k], i = v, i + 1 end end
assert((loadstring or load)(src, "=step1"))()
print = say

local tbl, id = s.tbl, s.id
local methodSpent = oracle.spent()

-- 2. the rival: 25 players drawn at random from the whole file
ezr.srand(10)
local random = ezr.some(tbl.rows, 25)
for _, row in ipairs(random) do tbl:disty(row) end -- buys the label

-- 3. score both sides with the same yardstick (d2h, lower is better)
local function best10(rows)
  return ezr.slice(ezr.keysort(rows, tbl:Y()), 1, 10) end

local function report(name, rows)
  local d = ezr.sorted(ezr.map(rows, tbl:Y()))
  local function mean(at) return ezr.adds(ezr.map(rows, at)).mu end
  local mu = ezr.adds(d).mu
  print(("%-26s %3d   %7.1f   %8.1f   %.3f"):format(
        name, #rows, mean(tbl.cols.y[1].at), mean(tbl.cols.y[2].at), mu))
  return d, mu end

print(("Labels bought: %d for our method, %d more for random picking.\n")
      :format(methodSpent, oracle.spent() - methodSpent))
print("group                        n  mean OVR   mean age   mean d2h")
local ours, ourMu     = report("our method's 10 picks", s.top)
local theirs, theirMu = report("best 10 of 25 random", best10(random))
report("typical random player", random)

-- 4. is the gap more than luck?
local yes = ourMu < theirMu and not ezr.same(ours, theirs)

print(("\nCohen %.2f (needs > 0.35), Cliff's delta %.2f (needs > 0.195), KS %.2f (needs > 1.36)")
      :format(ezr.cohen(ours, theirs), ezr.cliffs(ours, theirs), ezr.ks(ours, theirs)))
print("A difference counts if any one of these tests clears its bar.")
print(yes and
  "\nAnswer: yes, our method's picks are clearly better than random picking." or
  "\nAnswer: no, this run does not show our method clearly beating random picking.")
print("This is one run with half the usual labels per side, so treat it as a check, not proof.")

print(('{"verdict": "%s", "picks": [%s]}'):format(
      yes and "yes" or "no", table.concat(s.picks, ", ")))
