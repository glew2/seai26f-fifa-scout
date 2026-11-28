-- step4.lua: "As new scouting reports come in one at a time, tell me right
-- away if each player is worth a closer look"
-- Start from fifa1000.csv as the reference pool. Each streamed report is judged
-- the moment it arrives, using only the reference plus the reports already
-- seen. A player is flagged if either test passes:
--   (a) his distance to heaven (high OVR+, low Age-) is in the best 10% of
--       everyone seen so far, or
--   (b) he is young (<= 23) and his OVR sits >= 1.5 sd above players of his
--       own age.
-- After the decision, the report joins the pool, so later judgements use it.
package.path = "../../../?.lua;../../../src/?.lua;" .. package.path
local ezr = require"ezr"

local FILE   = "../../../data/fifa1000.csv"
local STREAM = "../../../data/stream_reports.csv"
ezr.srand(ezr.the.seed)

local floor = math.floor
local TOP   = 0.10   -- best fraction of the pool, by d2h
local ZAGE  = 1.5    -- sd above same-age peers
local YOUNG = 23     -- age limit for the peer test

local t = ezr.Tbl(ezr.csv(FILE))

local ovr, age
for _, c in ipairs(t.cols.y) do
  if c.name == "OVR+" then ovr = c end
  if c.name == "Age-" then age = c end end
assert(ovr and age, "missing goal columns")

-- OVR summaries per age, updated as reports arrive
local byAge = {}
local function addAge(r)
  local a, o = r[age.at], r[ovr.at]
  if type(a) == "number" and type(o) == "number" then
    byAge[a] = byAge[a] or ezr.Num()
    byAge[a]:add(o) end end
for _, r in ipairs(t.rows) do addAge(r) end

local function zAge(r)
  local n = byAge[r[age.at]]
  if not n or n.n < 5 then return 0 end
  return (r[ovr.at] - n.mu) / (n:div() + 1e-32) end

local function known(r)
  return type(r[ovr.at]) == "number" and type(r[age.at]) == "number" end

-- d2h cutoff for the best TOP fraction of the current pool
local function cutoff()
  local ds = {}
  for _, r in ipairs(t.rows) do
    if known(r) then ds[#ds + 1] = t:disty(r) end end
  table.sort(ds)
  return ds[math.max(1, floor(TOP * #ds))] end

print(("reference players: %d   mean OVR %.1f   mean Age %.1f"):format(
  #t.rows, ovr.mu, age.mu))
print(("rule: flag if d2h in best %d%% of pool so far, or age<=%d and zAge>=%.1f")
  :format(floor(100 * TOP + 0.5), YOUNG, ZAGE))
print("")
print(("%5s %5s %5s %6s %6s %6s %7s  %s"):format(
  "row", "OVR", "Age", "d2h", "cut", "zAge", "pool", "decision"))

local src = ezr.csv(STREAM)
src() -- header
local flagged, n, row = {}, 0, -1
for r in src do
  row = row + 1
  n = n + 1
  local flag, why, d, cut, z = false, "", nil, nil, nil
  if known(r) then
    cut = cutoff()
    d   = t:disty(r)
    z   = zAge(r)
    if d <= cut then flag, why = true, "top d2h" end
    if r[age.at] <= YOUNG and z >= ZAGE then
      flag = true
      why = (why == "" and "" or why .. "+") .. "beats age peers" end
  end
  if flag then flagged[#flagged + 1] = row end
  if flag or row < 10 then
    print(("%5d %5s %5s %6s %6s %6s %7d  %s"):format(
      row, tostring(r[ovr.at]), tostring(r[age.at]),
      d and ("%.3f"):format(d) or "?",
      cut and ("%.3f"):format(cut) or "?",
      z and ("%.2f"):format(z) or "?",
      #t.rows, flag and ("FLAG (" .. why .. ")") or "pass")) end
  -- now this report becomes part of what we know
  t:add(r)
  addAge(r)
end

print("")
print(("reports read: %d   flagged: %d (%.1f%%)"):format(
  n, #flagged, n > 0 and 100 * #flagged / n or 0))
print("(rows not flagged are shown only for the first 10 reports)")

local parts = {}
for _, p in ipairs(flagged) do parts[#parts + 1] = tostring(p) end
print('{"flagged": [' .. table.concat(parts, ", ") .. ']}')
