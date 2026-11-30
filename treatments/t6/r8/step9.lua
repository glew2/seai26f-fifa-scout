-- step9.lua: "Spot a player whose stats look like a data entry error"
-- A real player's stats agree with each other. So, using the free columns of
-- scout1000, predict each stat from his other stats, and flag the reports where
-- one stat is far from its prediction. No labels are needed or bought.
-- (Earlier steps are scripts that spend labels when required, so this reuses
-- ezr directly, with the same goalkeeper idea as step 2.)
local ezr = require"ezr"

local ref = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local new = ezr.Tbl(ezr.csv("../../../data/suspect_reports.csv"))
assert(table.concat(ref.cols.names, ",") == table.concat(new.cols.names, ","),
       "report columns differ from scout1000.csv")

local at = {}
for j, name in ipairs(ref.cols.names) do at[name] = j end

-- A goalkeeper's headline stats repeat his GK stats. Ask for 3 of 5 to match,
-- so that one typing error cannot change which group he is in.
local function keeper(r)
  local n = 0
  for head, gk in pairs{PAC = "GK Diving", SHO = "GK Handling",
                        PAS = "GK Kicking", DRI = "GK Reflexes",
                        PHY = "GK Positioning"} do
    if r[at[head]] == r[at[gk]] then n = n + 1 end end
  return n >= 3 end

local function inverse(A)
  local n, B = #A, {}
  for i = 1, n do
    B[i] = {}
    for j = 1, n do B[i][j] = i == j and 1 or 0 end end
  for i = 1, n do
    local p = A[i][i]
    for c = 1, n do A[i][c], B[i][c] = A[i][c] / p, B[i][c] / p end
    for j = 1, n do
      if j ~= i then
        local f = A[j][i]
        for c = 1, n do
          A[j][c] = A[j][c] - f * A[i][c]
          B[j][c] = B[j][c] - f * B[i][c] end end end end
  return B end

-- Returns a function: row -> {column -> {gap, expected value}}
local function learn(rows, isKeeper)
  local g, cols = ref:clone(rows), {}
  for _, c in ipairs(g.cols.x) do
    -- outfield players' GK numbers are only filler, so leave them out
    if isKeeper or not c.name:find"^GK " then ezr.push(cols, c) end end
  local function z(r)
    local out = {}
    for j, c in ipairs(cols) do
      local v = r[c.at]
      out[j] = type(v) == "number" and (v - c.mu) / (c:div() + 1e-32) or 0 end
    return out end
  local C, Z = {}, ezr.map(rows, z)
  for i = 1, #cols do
    C[i] = {}
    for j = 1, #cols do
      local s = 0
      for _, u in ipairs(Z) do s = s + u[i] * u[j] end
      C[i][j] = s / (#rows - 1) + (i == j and 0.01 or 0) end end
  local P = inverse(C)
  local function residuals(u)
    local out = {}
    for i = 1, #cols do
      local s = 0
      for j = 1, #cols do s = s + P[i][j] * u[j] end
      out[i] = s / P[i][i] end
    return out end
  local spread = {}
  for i = 1, #cols do spread[i] = ezr.Num() end
  for _, u in ipairs(Z) do
    for i, e in ipairs(residuals(u)) do spread[i]:add(e) end end
  return function(r)
    local out = {}
    for i, e in ipairs(residuals(z(r))) do
      local c = cols[i]
      local sd = c:div() + 1e-32
      -- floor of 1 stat point, so rounding is never called an error
      local gap = math.abs(e) / math.max(spread[i]:div(), 1 / sd)
      if type(r[c.at]) == "number" then
        out[c.at] = {gap = gap, want = r[c.at] - e * sd} end end
    return out end end

local groups = {[true] = {}, [false] = {}}
for _, r in ipairs(ref.rows) do ezr.push(groups[keeper(r)], r) end
local model = {[true]  = learn(groups[true], true),
               [false] = learn(groups[false], false)}

local range = {}
for _, c in ipairs(ref.cols.x) do
  local lo, hi = math.huge, -math.huge
  for _, r in ipairs(ref.rows) do
    local v = r[c.at]
    if type(v) == "number" then lo, hi = math.min(lo, v), math.max(hi, v) end end
  range[c.at] = {lo = lo, hi = hi} end

-- A row's suspicion is its single worst stat. Impossible values come first.
local function check(r)
  local gaps = model[keeper(r)](r)
  local worst = {score = 0, name = "-", value = "-", why = ""}
  for _, c in ipairs(ref.cols.x) do
    local v, g, m = r[c.at], gaps[c.at], range[c.at]
    local slack = 0.1 * (m.hi - m.lo)
    local score, why = g and g.gap or 0, g and ("expected about %.0f"):format(g.want)
    if v ~= "?" and type(v) ~= "number" then
      score, why = 1000, "not a number"
    elseif v ~= "?" and (v < m.lo - slack or v > m.hi + slack) then
      score = 100 + math.abs(v - (m.lo + m.hi) / 2) / (m.hi - m.lo + 1e-32)
      why = ("normal range is %.0f to %.0f"):format(m.lo, m.hi) end
    if score > worst.score then
      worst = {score = score, name = c.name, value = tostring(v), why = why} end end
  return worst end

-- The bar: only 1 in 100 of the known players looks stranger than this.
local usual = ezr.sorted(ezr.map(ref.rows, function(r) return check(r).score end))
local bar = usual[math.floor(0.99 * #usual)]

local found = {}
for j, r in ipairs(new.rows) do
  local s = check(r)
  s.row = j - 1
  ezr.push(found, s) end
found = ezr.keysort(found, function(s) return -s.score end)

print("Labels bought: 0 of 50 (only the free columns are needed)")
print(("Checked %d reports. Suspicion bar: %.2f\n"):format(#new.rows, bar))
print("rank  row  score  odd stat              value  why")
local picks = {}
for _, s in ipairs(ezr.slice(found, 1, 10)) do
  if s.score > bar then
    ezr.push(picks, s.row)
    print(("%4d %4d %6.1f  %-20s %6s  %s"):format(
          #picks, s.row, s.score, s.name, s.value, s.why)) end end

print("\nThese are suspects, not proven errors: please check the original reports.")
print('{"suspects": [' .. table.concat(picks, ", ") .. ']}')
