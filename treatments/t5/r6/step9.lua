-- step9.lua: "Spot a player whose stats look like a data entry error"
-- 1. Impossible entries (text, out of range, fractions where only whole
--    numbers occur) are reported first.
-- 2. Otherwise, each stat is predicted from the player's other stats, using
--    the 1,000 pool players (keepers and outfield players separately). A stat
--    far from its prediction, in typical misses, is suspicious.
-- 3. The alarm level comes from the pool itself: a report is listed only if it
--    is stranger than 99% of pool players of its kind (each scored by a model
--    that did not train on him).
-- No labels are needed: the check uses only the free columns.
local ezr = require"ezr"

local POOL    = "../../../data/scout1000.csv"
local REPORTS = "../../../data/suspect_reports.csv"
local FOLDS, LEVEL, MOST = 5, 0.99, 10

---------------------------------------------------------------- data
local function read(file)
  local src = ezr.csv(file)
  local names, rows = src(), {}
  for cells in src do
    local r, bad = {}, {}
    for j, name in ipairs(names) do
      local v = cells[j]
      if type(v) == "number" then r[name] = v
      elseif v ~= nil and v ~= "?" and v ~= "" then bad[#bad+1] = name end
    end
    rows[#rows+1] = {v = r, bad = bad}
  end
  return names, rows
end

local names, pool = read(POOL)
local _, reports = read(REPORTS)

local GK = {"GK Diving","GK Handling","GK Kicking","GK Positioning","GK Reflexes"}
local isGKname = {}
for _, n in ipairs(GK) do isGKname[n] = true end
local small = {["Weak foot"] = true, ["Skill moves"] = true}

local free = {}
for _, n in ipairs(names) do
  if not n:find"[+-]$" then free[#free+1] = n end
end

-- Outfield players carry non-integer (filled-in) goalkeeping values.
-- A majority vote, so one wrong entry does not change a player's type.
local function isKeeper(r)
  local whole, frac = 0, 0
  for _, n in ipairs(GK) do
    if r[n] then
      if r[n] % 1 == 0 then whole = whole + 1 else frac = frac + 1 end
    end
  end
  if whole >= 3 then return true end
  if frac >= 3 then return false end
  return (r["Standing Tackle"] or 99) < 30 and (r["Finishing"] or 99) < 30
     and (r["Dribbling"] or 99) < 35
end

---------------------------------------------------------------- maths
local function inverse(A)
  local n, M = #A, {}
  for i = 1, n do
    M[i] = {}
    for j = 1, n do
      M[i][j] = A[i][j]
      M[i][n+j] = i == j and 1 or 0
    end
  end
  for p = 1, n do
    local P = M[p]
    local piv = P[p]
    for c = p, 2*n do P[c] = P[c] / piv end
    for r = 1, n do
      local R = M[r]
      local m = R[p]
      if r ~= p and m ~= 0 then
        for c = p, 2*n do R[c] = R[c] - m * P[c] end
      end
    end
  end
  local out = {}
  for i = 1, n do
    out[i] = {}
    for j = 1, n do out[i][j] = M[i][n+j] end
  end
  return out
end

-- One matrix inverse gives a ridge regression of every column on the others.
local function fit(rows, cols, lambda)
  local d, mu, sd = #cols, {}, {}
  for j, name in ipairs(cols) do
    local s = ezr.Num(name)
    for _, p in ipairs(rows) do if p.v[name] then s:add(p.v[name]) end end
    mu[j], sd[j] = s.mu, s:div()
    if sd[j] < 1e-6 then sd[j] = 1 end
  end
  local C = {}
  for j = 1, d do
    C[j] = {}
    for k = 1, d do C[j][k] = j == k and lambda or 0 end
  end
  for _, p in ipairs(rows) do
    local z = {}
    for j, name in ipairs(cols) do
      z[j] = p.v[name] and (p.v[name] - mu[j]) / sd[j] or 0
    end
    for j = 1, d do
      for k = 1, d do C[j][k] = C[j][k] + z[j] * z[k] / (#rows - 1) end
    end
  end
  return {cols = cols, mu = mu, sd = sd, P = inverse(C)}
end

-- gap between each stat and its prediction (in column spreads)
local function residuals(m, p)
  local z, gaps, d = {}, {}, #m.cols
  for j, name in ipairs(m.cols) do
    if p.v[name] then z[j] = (p.v[name] - m.mu[j]) / m.sd[j]
    else z[j] = 0; gaps[#gaps+1] = j end
  end
  local function miss(j)
    local s = 0
    for k = 1, d do s = s + m.P[j][k] * z[k] end
    return s / m.P[j][j]
  end
  for _ = 1, (#gaps > 0 and 20 or 0) do   -- fill missing stats
    for _, j in ipairs(gaps) do z[j] = z[j] - miss(j) end
  end
  local out = {}
  for j, name in ipairs(m.cols) do
    if p.v[name] then out[j] = miss(j) end
  end
  return out
end

---------------------------------------------------------------- one model per type
local function strangest(g, res)
  local top, at = 0, nil
  for j = 1, #g.cols do
    if res[j] then
      local v = math.abs(res[j]) / g.scale[j]
      if v > top then top, at = v, j end
    end
  end
  return top, at
end

local function build(rows, keeper)
  local cols = {}
  for _, n in ipairs(free) do
    if keeper or not isGKname[n] then cols[#cols+1] = n end
  end
  local best
  for _, lambda in ipairs{0.003, 0.01, 0.03, 0.1, 0.3} do
    local held = {}
    for f = 0, FOLDS - 1 do
      local train, test = {}, {}
      for i, p in ipairs(rows) do
        if i % FOLDS == f then test[#test+1] = p else train[#train+1] = p end
      end
      local m = fit(train, cols, lambda)
      for _, p in ipairs(test) do held[#held+1] = residuals(m, p) end
    end
    local scale, total = {}, 0
    for j = 1, #cols do
      local e = {}
      for _, res in ipairs(held) do
        if res[j] then e[#e+1] = res[j]^2 end
      end
      table.sort(e)
      local keep, s = math.max(1, math.floor(0.99 * #e)), 0
      for i = 1, keep do s = s + (e[i] or 0) end
      scale[j] = math.max(0.05, math.sqrt(s / keep))
      total = total + scale[j]
    end
    if not best or total < best.total then
      best = {total = total, lambda = lambda, scale = scale, held = held}
    end
  end
  local g = {cols = cols, scale = best.scale,
             model = fit(rows, cols, best.lambda)}
  local scores = {}
  for _, res in ipairs(best.held) do scores[#scores+1] = (strangest(g, res)) end
  table.sort(scores)
  g.limit = scores[math.max(1, math.ceil(LEVEL * #scores))]
  -- which columns only ever hold whole numbers, and the range of each
  g.whole, g.lo, g.hi = {}, {}, {}
  for _, n in ipairs(free) do
    g.whole[n] = true
    for _, p in ipairs(rows) do
      local v = p.v[n]
      if v then
        if v % 1 ~= 0 then g.whole[n] = false end
        g.lo[n] = math.min(g.lo[n] or v, v)
        g.hi[n] = math.max(g.hi[n] or v, v)
      end
    end
  end
  return g
end

local byType = {[true] = {}, [false] = {}}
for _, p in ipairs(pool) do table.insert(byType[isKeeper(p.v)], p) end
local group = {[true] = build(byType[true], true),
               [false] = build(byType[false], false)}

---------------------------------------------------------------- check reports
local function impossible(p, g, keeper)
  if #p.bad > 0 then return p.bad[1], "is not a number" end
  for _, n in ipairs(free) do
    local v = p.v[n]
    if v then
      local top = small[n] and 5 or 99
      if v < 1 or v > top then
        return n, ("= %s is outside 1..%d"):format(tostring(v), top)
      end
      if g.whole[n] and v % 1 ~= 0 then
        return n, ("= %s should be a whole number"):format(tostring(v))
      end
      if not keeper and isGKname[n] and g.lo[n]
         and (v < g.lo[n] - 5 or v > g.hi[n] + 5) then
        return n, ("= %s is far from any outfield player's value"):format(
               tostring(v))
      end
    end
  end
end

local found = {}
for i, p in ipairs(reports) do
  local keeper = isKeeper(p.v)
  local g = group[keeper]
  local name, why = impossible(p, g, keeper)
  local res = residuals(g.model, p)
  local top, at = strangest(g, res)
  local ratio = top / g.limit
  if name then
    found[#found+1] = {row = i - 1, keeper = keeper, rank = 1000 + ratio,
                       why = name .. " " .. why}
  elseif at and ratio > 1 then
    local col = g.cols[at]
    local now = p.v[col]
    local expect = now - res[at] * g.model.sd[at]
    found[#found+1] = {row = i - 1, keeper = keeper, rank = ratio,
      why = ("%s = %d, other stats suggest about %.0f (%.1f x typical miss)")
            :format(col, math.floor(now + 0.5), expect, top)}
  end
end
table.sort(found, function(a, b)
  if a.rank == b.rank then return a.row < b.row end
  return a.rank > b.rank
end)

---------------------------------------------------------------- report
print("Which new reports look like they contain a data entry error?")
print(("Reports checked: %d, against %d pool players. Labels bought: 0."):format(
      #reports, #pool))
print(("Reports raising an alarm: %d (at most %d are listed)."):format(
      #found, MOST))
print("")
print("rank  row  type      what looks wrong")
local ids = {}
for k = 1, math.min(MOST, #found) do
  local f = found[k]
  print(("%4d %4d  %-8s  %s"):format(
        k, f.row, f.keeper and "keeper" or "outfield", f.why))
  ids[k] = f.row
end
if #ids == 0 then print("  none: no report is stranger than the usual pool player") end
print("")
print("These are suspicions to verify against the source, not proof of an error.")
print("The stat named is the likeliest culprit. Small errors can go unnoticed, and")
print("age and overall rating are hidden in these reports, so they are not checked.")
print('{"suspects": [' .. table.concat(ids, ", ") .. ']}')
