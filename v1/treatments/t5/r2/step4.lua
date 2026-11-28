-- step4.lua: "As new scouting reports come in one at a time, tell me
-- right away if each player is worth a closer look"
-- Reference pool: fifa1000.csv. Reports from stream_reports.csv arrive
-- one at a time, in file order. For each report:
--   (1) if a goal cell (OVR+ or Age-) is "?", fill it in with a
--       5-nearest-neighbour guess over ezr's distx (x columns only);
--   (2) score it by distance to heaven (ezr disty over OVR+ and Age-),
--       using only the pool seen so far;
--   (3) flag it if it is at least as close to heaven as the best 10%
--       of everyone seen so far (fifa1000 plus earlier reports);
--   (4) fold the report into the pool, so later decisions use it.
-- No look-ahead: each decision is made before the next row is read.
local ezr = require"ezr"

local TRAIN  = "../../../data/fifa1000.csv"
local STREAM = "../../../data/stream_reports.csv"
local TOP    = 0.10   -- flag the best 10% so far
local K      = 5

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv(TRAIN))

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing OVR+ or Age- column")

-- fill any unknown goal cells by k nearest neighbours in the pool
local function fill(row)
  local missing = false
  for _, y in ipairs(tbl.cols.y) do
    if row[y.at] == "?" or row[y.at] == nil then missing = true end end
  if not missing then return false end
  local best = {}
  for _, r in ipairs(tbl.rows) do
    local d = tbl:distx(row, r)
    if #best < K or d < best[#best][1] then
      local j = (#best < K) and #best + 1 or K
      best[j] = {d, r}
      while j > 1 and best[j][1] < best[j-1][1] do
        best[j], best[j-1] = best[j-1], best[j]; j = j - 1 end end end
  for _, y in ipairs(tbl.cols.y) do
    if row[y.at] == "?" or row[y.at] == nil then
      local num, den = 0, 0
      for _, p in ipairs(best) do
        local w = 1 / (p[1] + 1e-6)
        num, den = num + w * p[2][y.at], den + w end
      row[y.at] = num / den end end
  return true end

-- d2h cutoff for the best TOP fraction of the pool so far
local function cutoff()
  local ds = ezr.sorted(ezr.map(tbl.rows, tbl:Y()))
  local k = math.max(1, math.floor(#ds * TOP))
  return ds[k] end

print(("reference players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #tbl.rows, ovr.mu, ovr:div(), age.mu, age:div()))
print(("rule: flag a report if its d2h is within the best %d%% seen so far"):format(
  math.floor(TOP * 100 + 0.5)))
print("")
print(("%4s %5s %5s %7s %7s %s"):format("row", "OVR", "Age", "d2h", "cutoff", "flag"))

local src = ezr.csv(STREAM)
src()  -- skip header
local flagged, n, guessedGoals = {}, 0, 0
for row in src do
  local id = n
  n = n + 1
  if fill(row) then guessedGoals = guessedGoals + 1 end
  local cut = cutoff()
  local d   = tbl:disty(row)
  local hit = d <= cut
  if hit then
    flagged[#flagged + 1] = id
    print(("%4d %5s %5s %7.3f %7.3f %s"):format(
      id, ezr.show(row[ovr.at]), ezr.show(row[age.at]), d, cut, "LOOK")) end
  tbl:add(row)   -- now this report is part of what we have seen
end

print("")
print(("reports read: %d   flagged: %d (%.1f%%)   goals guessed by knn: %d"):format(
  n, #flagged, n > 0 and 100 * #flagged / n or 0, guessedGoals))
print("Note: d2h = distance to heaven (0 best) over OVR+ (high) and Age- (young);")
print("      only flagged reports are listed above.")

print('{"flagged": [' .. table.concat(flagged, ", ") .. ']}')
