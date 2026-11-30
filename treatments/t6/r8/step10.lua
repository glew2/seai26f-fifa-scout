-- step10.lua: "Does our scouting method beat just picking players at random?"
-- The 50-label budget is split evenly: step 1's method gets 25 labels and
-- random picking gets 25. Each side then puts forward its 10 best players.
package.path = (arg[0]:gsub("[^/\\]*$", "")) .. "?.lua;" .. package.path
local ezr = require"ezr"

-- Reuse step 1, run quietly. Its active learner gets 10 labels instead of 35,
-- which with its 3 rounds of 5 makes 25. Keep its table and labelled players.
local Tree, acquirer, say = ezr.Tree, ezr.TBL.acquirer, print
local tbl, lab
ezr.TBL.acquirer = function(t) return acquirer(t, 10) end
ezr.Tree = function(t, rows, ...)
  tbl, lab = t, rows
  return Tree(t, rows, ...) end
print = function() end
require"step1"
print, ezr.Tree, ezr.TBL.acquirer = say, Tree, acquirer

-- Random picking: 25 players chosen blindly from all 1000.
local random = ezr.some(tbl.rows, #lab)
for _, r in ipairs(random) do tbl:disty(r) end -- buys the labels

-- Score both sides only now, so they share one yardstick.
local ovr, age = tbl.cols.y[1].at, tbl.cols.y[2].at
local function top(rows)
  local best = ezr.slice(ezr.keysort(rows, tbl:Y()), 1, 10)
  local d = ezr.map(best, tbl:Y())
  local function mean(f) return ezr.adds(ezr.map(best, f)).mu end
  return best, d, {ezr.adds(d).mu, mean(ovr), mean(age)} end

local ours, a, us = top(lab)
local _, b, them = top(random)
local real = not ezr.same(a, b)
local verdict = (us[1] < them[1] and real) and "yes" or "no"

print(("Labels bought: %d of 50 (%d for our method, %d for random picking)\n")
      :format(require"oracle".spent(), #lab, #random))
print("Average of each side's 10 best players (d2h: 0 = ideal young star)")
print(("%-15s %6s %6s %6s"):format("", "d2h", "OVR", "age"))
print(("%-15s %6.3f %6.1f %6.1f"):format("our method", us[1], us[2], us[3]))
print(("%-15s %6.3f %6.1f %6.1f"):format("random picking", them[1], them[2], them[3]))
print("\nIs the difference more than noise? " .. (real and "yes" or "no"))
print(verdict == "yes"
  and "Answer: yes, our method found better young players than random picking."
  or  "Answer: no, this trial does not show our method beating random picking.")
print("Caution: this is one trial, and our method ran on half its usual budget.")

local id, picks = {}, {}
for j, r in ipairs(tbl.rows) do id[r] = j - 1 end
for _, r in ipairs(ours) do ezr.push(picks, id[r]) end
print(('{"verdict": "%s", "picks": [%s]}'):format(
      verdict, table.concat(picks, ", ")))
