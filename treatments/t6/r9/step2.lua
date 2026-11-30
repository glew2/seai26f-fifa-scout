-- step2.lua: "Guess a player's overall rating from his stats"
-- Buy OVR+ for 50 random players, then guess each new player's OVR+
-- as the distance-weighted mean of his K nearest labelled players
-- (ezr's distx over the free columns). Leave-one-out error is shown
-- as a demo of how good the guesses are.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, GUESS = "../../../data/scout1000.csv", "../../../data/guess_reports.csv"
local BUDGET, K = 50, 5

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
local ovr = tbl.cols.y[1]

-- 1. buy OVR+ for a random sample of the pool
ezr.srand(ezr.the.seed)
local lab = {}
for _, r in ipairs(ezr.some(rows, BUDGET)) do
  r[ovr.at] = oracle.label(idx[r])["OVR+"]
  ezr.push(lab, r) end

-- 2. guess = inverse-distance-weighted mean of K nearest labels
local function guess(r, pool)
  local near = ezr.slice(ezr.keysort(pool,
                 function(z) return tbl:distx(r, z) end), 1, K)
  local w, s = 0, 0
  for _, z in ipairs(near) do
    local d = 1 / (tbl:distx(r, z) + 1e-6)
    w, s = w + d, s + d * z[ovr.at] end
  return s / w end

-- 3. demo: leave-one-out error on the labelled rows
local err = 0
for j, r in ipairs(lab) do
  local pool = {}
  for k, z in ipairs(lab) do if k ~= j then ezr.push(pool, z) end end
  err = err + math.abs(guess(r, pool) - r[ovr.at]) end
print(("leave-one-out mean abs error on %d labels: %.2f"):format(#lab, err / #lab))
print("labels spent: " .. oracle.spent())

-- 4. guess the new players
local g = ezr.csv(GUESS); g()  -- skip header
local out = {}
for r in g do ezr.push(out, ("%.1f"):format(guess(r, lab))) end
print(("\n%5s %6s"):format("row", "OVR+?"))
for j = 1, math.min(10, #out) do print(("%5d %6s"):format(j - 1, out[j])) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
