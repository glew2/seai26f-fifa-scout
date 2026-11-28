-- step7.lua: "Show me the best trade-offs between how good a player is
-- and how young he is"
--
-- Method: the Pareto front over the two goals, OVR+ (maximize) and Age-
-- (minimize). Player A "dominates" player B if A is at least as highly
-- rated AND at least as young as B, and strictly better on one of them.
-- The best trade-offs are the players nobody dominates: for each age,
-- no younger-or-same-age player has a higher rating. Players tied on
-- both goals are all kept.
-- Each front player is also shown with his d2h (distance to heaven, as
-- in step 1). d2h picks one blend of the two goals; the front shows
-- every non-dominated blend.

local ezr = require"ezr"

local FILE = "../../../data/fifa1000.csv"

-- load, remembering 0-based row numbers ------------------------------
local header, rows = nil, {}
for r in ezr.csv(FILE) do
  if header then rows[#rows + 1] = r else header = r end end

local tbl = ezr.Tbl({header})
local rowid = {}
for j, r in ipairs(rows) do tbl:add(r); rowid[r] = j - 1 end

local ovr, age
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end

-- candidates: rows with both goals known ------------------------------
local cand = {}
for _, r in ipairs(tbl.rows) do
  if type(r[ovr.at]) == "number" and type(r[age.at]) == "number" then
    cand[#cand + 1] = r end end

local function dominates(a, b)
  local oa, ob = a[ovr.at], b[ovr.at]
  local aa, ab = a[age.at], b[age.at]
  return oa >= ob and aa <= ab and (oa > ob or aa < ab) end

-- Pareto front (O(n^2), fine for 1,000 rows) --------------------------
local front = {}
for _, b in ipairs(cand) do
  local beaten = false
  for _, a in ipairs(cand) do
    if a ~= b and dominates(a, b) then beaten = true; break end end
  if not beaten then front[#front + 1] = b end end

-- youngest first; ties by row number
table.sort(front, function(a, b)
  if a[age.at] ~= b[age.at] then return a[age.at] < b[age.at] end
  if a[ovr.at] ~= b[ovr.at] then return a[ovr.at] > b[ovr.at] end
  return rowid[a] < rowid[b] end)

-- report ------------------------------------------------------------
print(("players: %d   OVR mean %.1f sd %.1f   Age mean %.1f sd %.1f"):format(
  #tbl.rows, ovr:mid(), ovr:div(), age:mid(), age:div()))
print(("best trade-offs (Pareto front on OVR+ up, Age- down): %d players")
  :format(#front))
print("")
print(("%6s %5s %5s %8s  %s"):format("row", "Age", "OVR", "d2h", "note"))
local bestD, bestRow = math.huge, nil
for _, r in ipairs(front) do
  local d = tbl:disty(r)
  if d < bestD then bestD, bestRow = d, r end end
for _, r in ipairs(front) do
  print(("%6d %5d %5d %8.3f  %s"):format(
    rowid[r], r[age.at], r[ovr.at], tbl:disty(r),
    r == bestRow and "<- best single blend (lowest d2h)" or ""))
end
print("")
print("Read the list top to bottom: each step trades some youth for a")
print("higher rating. No other player is both younger (or same age) and")
print("better rated than anyone on this list.")

local out = {}
for _, r in ipairs(front) do out[#out + 1] = tostring(rowid[r]) end
print('{"front": [' .. table.concat(out, ", ") .. ']}')
