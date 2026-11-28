-- step2.lua: "Guess a player's overall rating from his stats"
-- Learn from fifa1000.csv, then guess OVR+ for the 200 players in
-- guess_reports.csv (whose OVR+ cells are all "?").
--
-- Method: k-nearest neighbours. Each new player is compared with all
-- 1,000 known players using ezr's distx. That distance covers the x
-- columns: every column except the goals OVR+ and Age-. The guess is
-- the inverse-distance weighted mean OVR of the k closest players.
-- Before guessing, we check the method on a holdout split of the
-- known players. Its error is reported next to a "just guess the
-- mean" baseline.

local ezr = require"ezr"

local TRAIN = "../../../data/fifa1000.csv"
local GUESS = "../../../data/guess_reports.csv"
local K     = 7

-- load a csv as {header, rows}
local function load(file)
  local src, header, rows = ezr.csv(file), nil, {}
  for r in src do
    if header then rows[#rows + 1] = r else header = r end end
  return header, rows end

local header, known = load(TRAIN)
local tbl = ezr.Tbl(function() return nil end) -- placeholder, rebuilt below
tbl = ezr.Tbl({header})
for _, r in ipairs(known) do tbl:add(r) end

local ovr
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end end

-- k-NN guess of OVR for `row`, using the rows (and column stats) of `t`
local function guess(t, row)
  local ds = {}
  for _, r in ipairs(t.rows) do
    ds[#ds + 1] = {t:distx(row, r), r[ovr.at]} end
  table.sort(ds, function(a, b) return a[1] < b[1] end)
  local num, den = 0, 0
  for j = 1, math.min(K, #ds) do
    local w = 1 / (ds[j][1] + 1e-6)
    num, den = num + w * ds[j][2], den + w end
  return num / den end

-- ---- sanity check: holdout on the known players -------------------
ezr.srand(ezr.the.seed)
local rows = ezr.shuffle(tbl.rows)
local ntest = 200
local test  = ezr.slice(rows, 1, ntest)
local train = tbl:clone(ezr.slice(rows, ntest + 1))
local trainOvr = 0
for _, r in ipairs(train.rows) do trainOvr = trainOvr + r[ovr.at] end
trainOvr = trainOvr / #train.rows

local errK, errBase = 0, 0
for _, r in ipairs(test) do
  errK    = errK    + math.abs(guess(train, r) - r[ovr.at])
  errBase = errBase + math.abs(trainOvr - r[ovr.at]) end

print(("known players: %d   OVR mean %.1f  sd %.1f"):format(
  #tbl.rows, ovr:mid(), ovr:div()))
print(("holdout check (train %d, test %d, k=%d):"):format(
  #train.rows, #test, K))
print(("  mean abs error, k-NN        : %.2f"):format(errK / #test))
print(("  mean abs error, guess mean  : %.2f"):format(errBase / #test))
print("")

-- ---- the real job: guess the new players ---------------------------
local _, reports = load(GUESS)
local out = {}
print(("%4s %8s"):format("row", "OVR?"))
for j, r in ipairs(reports) do
  local g = guess(tbl, r)
  out[j] = ("%.1f"):format(g)
  if j <= 10 then print(("%4d %8.1f"):format(j - 1, g)) end
end
if #reports > 10 then print(("  ... %d more"):format(#reports - 10)) end
print("")
print(("Guessed OVR for %d new players by averaging their %d most"):format(
  #reports, K))
print("similar known players (closer players count more).")

print('{"guesses": [' .. table.concat(out, ", ") .. ']}')
