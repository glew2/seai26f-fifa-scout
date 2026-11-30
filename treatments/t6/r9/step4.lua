-- step4.lua: "As new reports come in one at a time, tell me right away
-- if each player is worth a closer look"
-- Buy both goals for 50 random players (as in step2), score each by
-- ezr's distance to heaven (disty: high OVR+, low Age-, as in step1).
-- Guess any player's d2h as the inverse-distance-weighted mean of his K
-- nearest labelled players (step2's guess, applied to d2h). The bar is
-- the best TOP fraction of guesses over scout1000. Each stream report
-- is then judged on arrival: flag it if its guess clears the bar.
-- Total spend: 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, STREAM = "../../../data/scout1000.csv", "../../../data/stream_reports.csv"
local BUDGET, K, TOP = 50, 5, 0.2

-- load (as in step1): keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

-- 1. buy both goals for a random sample (as in step2)
ezr.srand(ezr.the.seed)
local lab = {}
for _, r in ipairs(ezr.some(rows, BUDGET)) do
  local g = oracle.label(idx[r])
  r[ovr.at] = ovr:add(g["OVR+"])
  r[age.at] = age:add(g["Age-"])
  ezr.push(lab, r) end
local d2h = {}
for _, r in ipairs(lab) do d2h[r] = tbl:disty(r) end

-- 2. guess d2h = inverse-distance-weighted mean of K nearest labels
local function guess(r)
  local near = ezr.slice(ezr.keysort(lab,
                 function(z) return tbl:distx(r, z) end), 1, K)
  local w, s = 0, 0
  for _, z in ipairs(near) do
    local d = 1 / (tbl:distx(r, z) + 1e-6)
    w, s = w + d, s + d * d2h[z] end
  return s / w end

-- 3. the bar: best TOP fraction of guesses over the scout1000 pool
local gs = ezr.sorted(ezr.map(rows, guess))
local bar = gs[math.max(1, math.floor(TOP * #gs))]
print(("labels spent: %d   bar (guessed d2h, best %d%%): %.3f")
      :format(oracle.spent(), TOP * 100, bar))

-- 4. the stream: decide on each report as it arrives
local s = ezr.csv(STREAM); s()  -- skip header
local flagged, j = {}, -1
print(("\n%5s %8s %s"):format("row", "d2h?", "decision"))
for r in s do
  j = j + 1
  local g = guess(r)
  local yes = g <= bar
  if yes then ezr.push(flagged, j) end
  if yes then print(("%5d %8.3f %s"):format(j, g, "LOOK CLOSER")) end end
print(("\nflagged %d of %d reports"):format(#flagged, j + 1))
print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
