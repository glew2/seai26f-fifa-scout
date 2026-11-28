-- step4.lua: "As new scouting reports come in one at a time, tell me
-- right away if each player is worth a closer look"
--
-- Method: online screening by distance to heaven (d2h).
--   * Start from the 1,000 known players in fifa1000.csv. Their column
--     stats define what "good" means for the goals OVR+ (maximize) and
--     Age- (minimize).
--   * Reports from stream_reports.csv arrive one at a time, in file order.
--     For each arriving report:
--       1. score it with d2h against the CURRENT stats (0 = best:
--          high rating and young);
--       2. flag it if its d2h is at least as good as the top 10% of
--          everyone seen so far (known players plus earlier reports);
--       3. only then fold it into the table, so later decisions can use
--          it, but this decision never sees the future.
--   * If a report's OVR+ is missing ("?"), it is estimated by k-nearest
--     neighbours on the x columns, as in step 2. If its Age- is missing,
--     the current mean age is used.

local ezr = require"ezr"

local TRAIN  = "../../../data/fifa1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local TOP    = 0.10   -- flag reports in the best 10% of d2h seen so far
local K      = 7      -- neighbours used to estimate a missing OVR

-- load a csv as header, rows
local function load(file)
  local header, rows = nil, {}
  for r in ezr.csv(file) do
    if header then rows[#rows + 1] = r else header = r end end
  return header, rows end

local header, known = load(TRAIN)
local tbl = ezr.Tbl({header})
for _, r in ipairs(known) do tbl:add(r) end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

-- k-NN estimate of a goal value from the rows seen so far
local function knn(row, at)
  local ds = {}
  for _, r in ipairs(tbl.rows) do
    if type(r[at]) == "number" then
      ds[#ds + 1] = {tbl:distx(row, r), r[at]} end end
  table.sort(ds, function(a, b) return a[1] < b[1] end)
  local num, den = 0, 0
  for j = 1, math.min(K, #ds) do
    local w = 1 / (ds[j][1] + 1e-6)
    num, den = num + w * ds[j][2], den + w end
  return den > 0 and num / den or 0 end

-- fill any missing goal cells so the row can be scored and kept
local function complete(r)
  local row, guessed = ezr.copy(r), false
  for _, y in ipairs(tbl.cols.y) do
    if type(row[y.at]) ~= "number" then
      guessed = true
      if y == age then row[y.at] = y:mid()
      else row[y.at] = knn(row, y.at) end end end
  -- any missing x cells: replace by the column mean (keeps distx safe)
  for _, c in ipairs(tbl.cols.x) do
    if type(row[c.at]) ~= "number" then row[c.at] = c:mid() end end
  return row, guessed end

-- d2h cut-off for the best TOP fraction of rows seen so far
local function threshold()
  local ds = ezr.sorted(ezr.map(tbl.rows, tbl:Y()))
  return ds[math.max(1, math.ceil(TOP * #ds))] end

print(("known players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f")
  :format(#tbl.rows, ovr:mid(), ovr:div(), age:mid(), age:div()))
print(("rule: flag a report if its d2h is within the best %d%% of all")
  :format(math.floor(TOP * 100 + 0.5)))
print("players seen so far (decided before the report is added).")
print("")

local _, stream = load(STREAM)
local flagged = {}
print(("%5s %6s %5s %8s %8s  %s"):format(
  "row", "OVR", "Age", "d2h", "cut", "decision"))
for j, r in ipairs(stream) do
  local row, guessed = complete(r)
  local cut = threshold()
  local d   = tbl:disty(row)
  local yes = d <= cut
  if yes then flagged[#flagged + 1] = j - 1 end
  if yes then
    print(("%5d %6.1f %5d %8.3f %8.3f  %s%s"):format(
      j - 1, row[ovr.at], math.floor(row[age.at] + 0.5), d, cut,
      "LOOK CLOSER", guessed and " (OVR estimated)" or "")) end
  tbl:add(row)   -- now it becomes part of the history
end

print("")
print(("reports read: %d   flagged: %d (%.1f%%)"):format(
  #stream, #flagged, 100 * #flagged / math.max(1, #stream)))
print("Each flagged player, at the moment his report arrived, combined a")
print("rating and an age in the best 10% of every player seen up to then.")

local out = {}
for _, v in ipairs(flagged) do out[#out + 1] = tostring(v) end
print('{"flagged": [' .. table.concat(out, ", ") .. ']}')
