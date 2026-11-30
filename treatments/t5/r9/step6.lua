-- step6.lua : "Give me a simple rule of thumb for spotting a future star"
-- Plan (at most 50 oracle labels):
--   1. Standardise the free columns of the 1,000 scout rows.
--   2. Run k-means (k=50) and buy the label of the row nearest each
--      centre, so the labels cover every kind of player.
--   3. Score each labelled player by distance to heaven (d2h): high
--      OVR+ and low Age- are best. The best 20% are "future stars".
--   4. Build candidate conditions "column >= n" and "column <= n",
--      where n is a whole number taken from the labelled values.
--   5. Beam search over rules of up to 3 conditions that must all
--      hold. Score = F1 of (smoothed precision, recall) on the labelled
--      players. A rule must cover at least MINCOV labelled players.
--      A longer rule must beat a shorter one strictly.
--   6. Report the rule, how it does on the labels, and how many of the
--      1,000 players it would flag.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local K      = 50
local BUDGET = 50
local STARF  = 0.20   -- best fraction of labelled players = stars
local BEAM   = 12
local MINCOV = 4

ezr.srand(ezr.the.seed)

-- 1. Load the data.
local header, rows = nil, {}
for row in ezr.csv(PATH) do
  if not header then header = row else rows[#rows+1] = row end
end

local xat, ovrAt, ageAt = {}, nil, nil
for at, name in ipairs(header) do
  if name == "OVR+" then ovrAt = at
  elseif name == "Age-" then ageAt = at
  elseif not name:find"[+-]$" then xat[#xat+1] = at end
end
local P = #xat

local colMean, colSd = {}, {}
for c, at in ipairs(xat) do
  local s, n = 0, 0
  for _, r in ipairs(rows) do
    if type(r[at]) == "number" then s, n = s + r[at], n + 1 end
  end
  local m = n > 0 and s / n or 0
  local v = 0
  for _, r in ipairs(rows) do
    if type(r[at]) == "number" then v = v + (r[at] - m)^2 end
  end
  colMean[c] = m
  colSd[c] = math.sqrt(v / math.max(1, n - 1))
  if colSd[c] < 1e-9 then colSd[c] = 1 end
end
local function cell(r, c)
  local v = r[xat[c]]
  if type(v) == "number" then return v end
  return colMean[c]
end

local Z = {}
for j, r in ipairs(rows) do
  local z = {}
  for c = 1, P do z[c] = (cell(r, c) - colMean[c]) / colSd[c] end
  Z[j] = z
end
local function d2(a, b)
  local s = 0
  for c = 1, P do local d = a[c] - b[c]; s = s + d * d end
  return s
end

-- 2. k-means, then label the row nearest each centre.
local idxs = {}
for j = 1, #Z do idxs[j] = j end
local cent = {}
for _, j in ipairs(ezr.some(idxs, K)) do cent[#cent+1] = ezr.copy(Z[j]) end
local assign = {}
for _ = 1, 10 do
  for j = 1, #Z do
    local best, bd = 1, math.huge
    for k = 1, #cent do
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = k, d end
    end
    assign[j] = best
  end
  for k = 1, #cent do
    local s, n = {}, 0
    for c = 1, P do s[c] = 0 end
    for j = 1, #Z do
      if assign[j] == k then
        n = n + 1
        for c = 1, P do s[c] = s[c] + Z[j][c] end
      end
    end
    if n > 0 then for c = 1, P do cent[k][c] = s[c] / n end end
  end
end

local chosen, taken = {}, {}
for k = 1, #cent do
  local best, bd = nil, math.huge
  for j = 1, #Z do
    if not taken[j] then
      local d = d2(Z[j], cent[k])
      if d < bd then best, bd = j, d end
    end
  end
  if best and #chosen < BUDGET then
    taken[best] = true; chosen[#chosen+1] = best
  end
end

local lab = {}   -- {j=, ovr=, age=}
for _, j in ipairs(chosen) do
  if oracle.spent() < BUDGET then
    local got = oracle.label(j - 1)
    if type(got["OVR+"]) == "number" and type(got["Age-"]) == "number" then
      lab[#lab+1] = {j = j, ovr = got["OVR+"], age = got["Age-"]}
    end
  end
end
print(("labelled %d players (spent=%d)"):format(#lab, oracle.spent()))

-- 3. d2h and the star label.
local oLo, oHi, aLo, aHi = math.huge, -math.huge, math.huge, -math.huge
for _, p in ipairs(lab) do
  oLo, oHi = math.min(oLo, p.ovr), math.max(oHi, p.ovr)
  aLo, aHi = math.min(aLo, p.age), math.max(aHi, p.age)
end
for _, p in ipairs(lab) do
  local no = (p.ovr - oLo) / (oHi - oLo + 1e-32)
  local na = (p.age - aLo) / (aHi - aLo + 1e-32)
  p.d2h = math.sqrt(((1 - no)^2 + na^2) / 2)
end
lab = ezr.keysort(lab, function(p) return p.d2h end)
local nStar = math.max(3, math.floor(STARF * #lab + 0.5))
for i, p in ipairs(lab) do p.star = i <= nStar end
print(("future stars = best %d labelled players by d2h (high OVR, young)")
      :format(nStar))
print(("%6s %5s %5s %6s"):format("row", "OVR", "Age", "d2h"))
for i = 1, nStar do
  local p = lab[i]
  print(("%6d %5s %5s %6.3f"):format(p.j - 1, tostring(p.ovr),
        tostring(p.age), p.d2h))
end

-- 4. Candidate conditions, each pre-evaluated on the labelled rows.
local function holds(v, op, thr)
  if type(v) ~= "number" then return false end
  if op == ">=" then return v >= thr end
  return v <= thr
end

local conds = {}
for c, at in ipairs(xat) do
  local seen = {}
  for _, p in ipairs(lab) do
    local v = rows[p.j][at]
    if type(v) == "number" then
      for _, op in ipairs{">=", "<="} do
        local thr = op == ">=" and math.floor(v) or math.ceil(v)
        local key = op .. thr
        if not seen[key] then
          seen[key] = true
          local hit = {}
          for i, q in ipairs(lab) do hit[i] = holds(rows[q.j][at], op, thr) end
          conds[#conds+1] = {c = c, at = at, op = op, thr = thr, hit = hit}
        end
      end
    end
  end
end
print(("\n%d candidate conditions"):format(#conds))

-- 5. Beam search.
local function score(hit)
  local tp, n = 0, 0
  for i, p in ipairs(lab) do
    if hit[i] then
      n = n + 1
      if p.star then tp = tp + 1 end
    end
  end
  if n < MINCOV or tp == 0 then return -1, tp, n end
  local prec = (tp + 1) / (n + 2)
  local rec  = tp / nStar
  return 2 * prec * rec / (prec + rec), tp, n
end

local beam = {{conds = {}, hit = nil}}
local best = nil
for depth = 1, 3 do
  local cands, seenKey = {}, {}
  for _, rule in ipairs(beam) do
    for _, cd in ipairs(conds) do
      local dup = false
      for _, rc in ipairs(rule.conds) do
        if rc.c == cd.c and rc.op == cd.op then dup = true end
      end
      if not dup then
        local hit = {}
        for i = 1, #lab do
          hit[i] = cd.hit[i] and (rule.hit == nil or rule.hit[i])
        end
        local s, tp, n = score(hit)
        if s > 0 then
          local cs = ezr.copy(rule.conds); cs[#cs+1] = cd
          local ks = {}
          for _, x in ipairs(cs) do ks[#ks+1] = x.c .. x.op .. x.thr end
          table.sort(ks)
          local key = table.concat(ks, "|")
          if not seenKey[key] then
            seenKey[key] = true
            cands[#cands+1] = {conds = cs, hit = hit, s = s, tp = tp, n = n}
          end
        end
      end
    end
  end
  if #cands == 0 then break end
  cands = ezr.keysort(cands, function(r) return -r.s end)
  beam = ezr.slice(cands, 1, BEAM)
  if best == nil or beam[1].s > best.s + 1e-9 then best = beam[1] end
end

-- 6. Report.
local function ruleStr(r)
  local t = {}
  for _, cd in ipairs(r.conds) do
    t[#t+1] = ("%s %s %g"):format(header[cd.at], cd.op, cd.thr)
  end
  return table.concat(t, " AND ")
end

if not best then
  print("no rule found; falling back to an empty rule")
  print('{"rule": []}')
  return
end

print("\nRule of thumb for a future star:")
print("  IF " .. ruleStr(best))
print(("  on labelled players: flags %d, of which %d are stars (%d stars in all)")
      :format(best.n, best.tp, nStar))

local inO, inA, outO, outA = {}, {}, {}, {}
for i, p in ipairs(lab) do
  if best.hit[i] then inO[#inO+1] = p.ovr; inA[#inA+1] = p.age
  else outO[#outO+1] = p.ovr; outA[#outA+1] = p.age end
end
local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return #t > 0 and s / #t or 0
end
print(("  flagged:     mean OVR %.1f, mean Age %.1f (n=%d)")
      :format(mean(inO), mean(inA), #inO))
print(("  not flagged: mean OVR %.1f, mean Age %.1f (n=%d)")
      :format(mean(outO), mean(outA), #outO))

local cover = 0
for _, r in ipairs(rows) do
  local ok = true
  for _, cd in ipairs(best.conds) do
    if not holds(r[cd.at], cd.op, cd.thr) then ok = false; break end
  end
  if ok then cover = cover + 1 end
end
print(("  the rule flags %d of the %d scout players (%.1f%%); labels spent=%d")
      :format(cover, #rows, 100 * cover / #rows, oracle.spent()))

local parts = {}
for _, cd in ipairs(best.conds) do
  local name = header[cd.at]:gsub('"', '\\"')
  parts[#parts+1] = ('["%s", "%s", %g]'):format(name, cd.op, cd.thr)
end
print('{"rule": [' .. table.concat(parts, ", ") .. ']}')
