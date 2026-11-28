-- step2.lua: "Guess a player's overall rating from his stats"
-- Learn from fifa1000.csv, then guess OVR+ for each player in
-- guess_reports.csv (where OVR+ is "?"). Two learners from ezr:
--   (1) k-nearest neighbours over ezr's distx (x columns only),
--   (2) an ezr regression Tree whose Y is the OVR+ value itself.
-- A seeded 80/20 holdout on fifa1000 picks the better one (or
-- their average). The winner is refit on all 1,000 players and
-- used to guess.
local ezr = require"ezr"

local TRAIN = "../../../data/fifa1000.csv"
local GUESS = "../../../data/guess_reports.csv"
local K     = 5

ezr.the.maxd = 6   -- deeper trees suit regression
ezr.srand(ezr.the.seed)

local tbl = ezr.Tbl(ezr.csv(TRAIN))

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end end
assert(ovr, "no OVR+ column")

local function Yovr(r) return r[ovr.at] end

-- k nearest neighbours; inverse-distance weighted mean of OVR+
local function knn(model, rows, row)
  local best = {}   -- sorted list of {d, y}, size <= K
  for _, r in ipairs(rows) do
    local d = model:distx(row, r)
    if #best < K or d < best[#best][1] then
      local j = #best + 1
      if #best == K then j = K end
      best[j] = {d, r[ovr.at]}
      while j > 1 and best[j][1] < best[j-1][1] do
        best[j], best[j-1] = best[j-1], best[j]; j = j - 1 end
    end end
  local num, den = 0, 0
  for _, p in ipairs(best) do
    local w = 1 / (p[1] + 1e-6)
    num, den = num + w * p[2], den + w end
  return num / den end

-- build both learners on a set of rows
local function fit(rows)
  local model = tbl:clone(rows)
  local tree  = ezr.Tree(model, rows, Yovr, ezr.Num)
  return {
    knn  = function(row) return knn(model, rows, row) end,
    tree = function(row) return tree:leaf(model, row) end,
    avg  = function(row)
      return (knn(model, rows, row) + tree:leaf(model, row)) / 2 end }
end

-- holdout: 800 train, 200 test
local rows  = ezr.shuffle(tbl.rows)
local cut   = math.floor(#rows * 0.8)
local train = ezr.slice(rows, 1, cut)
local test  = ezr.slice(rows, cut + 1)
local ls    = fit(train)

print(("training players: %d   OVR mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div()))
print(("holdout check: train on %d, test on %d"):format(#train, #test))
print("")
print(("%-6s %8s %8s"):format("model", "MAE", "RMSE"))

local names, best, bestMae = {"knn", "tree", "avg"}, nil, math.huge
for _, name in ipairs(names) do
  local f, ae, se = ls[name], 0, 0
  for _, r in ipairs(test) do
    local e = f(r) - r[ovr.at]
    ae, se = ae + math.abs(e), se + e * e end
  local mae, rmse = ae / #test, math.sqrt(se / #test)
  print(("%-6s %8.2f %8.2f"):format(name, mae, rmse))
  if mae < bestMae then best, bestMae = name, mae end end

print("")
print(("chosen: %s (holdout MAE %.2f); refit on all %d players"):format(
  best, bestMae, #tbl.rows))

-- refit on everything, guess the new players
local final = fit(tbl.rows)[best]

local src = ezr.csv(GUESS)
src()  -- skip header
local guesses = {}
for row in src do
  guesses[#guesses + 1] = math.floor(final(row) * 10 + 0.5) / 10 end

print("")
print(("guessed %d players; first 10:"):format(#guesses))
print(("%4s %6s"):format("row", "OVR?"))
for j = 1, math.min(10, #guesses) do
  print(("%4d %6.1f"):format(j - 1, guesses[j])) end

local out = {}
for j, g in ipairs(guesses) do out[j] = ezr.show(g) end
print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
