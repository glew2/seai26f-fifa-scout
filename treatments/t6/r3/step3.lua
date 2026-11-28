-- step3.lua: "Do players with more skill moves really have higher ratings?"
-- Uses the free "Skill moves" column to split players into low (1-2) and
-- high (3-5) groups. It labels 25 random players from each group, which
-- uses the 50-label budget. It then compares their OVR+ with ezr's own
-- stats (cohen, cliffs, ks via ezr.same). Earlier steps are scripts, not
-- modules: requiring them would run them and spend the budget. So this
-- file reuses the same ezr calls they use (Tbl, csv, some, label, adds).
local ezr    = require"ezr"
local oracle = require"oracle"

local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model

local ovr, sm
for _, y in ipairs(tbl.cols.y) do if y.name == "OVR+" then ovr = y.at end end
for at, name in ipairs(tbl.cols.names) do if name == "Skill moves" then sm = at end end

-- 1. stratify on the free column, then label 25 per group
local low, high = {}, {}
for _, r in ipairs(tbl.rows) do ezr.push(r[sm] <= 2 and low or high, r) end
local labLow, labHigh = ezr.some(low, 25), ezr.some(high, 25)

local function ovrs(rows)
  local out = {}
  for _, r in ipairs(rows) do tbl:label(r); out[#out+1] = r[ovr] end
  return ezr.sorted(out) end
local lo, hi = ovrs(labLow), ovrs(labHigh)

-- 2. per-level summary of the labelled players
print(("Labels spent: %d"):format(oracle.spent()))
print("\nskill  n   meanOVR")
local byLevel = {}
for _, r in ipairs(labLow)  do byLevel[r[sm]] = byLevel[r[sm]] or ezr.Num(); byLevel[r[sm]]:add(r[ovr]) end
for _, r in ipairs(labHigh) do byLevel[r[sm]] = byLevel[r[sm]] or ezr.Num(); byLevel[r[sm]]:add(r[ovr]) end
for _, k in ipairs(ezr.keys(byLevel)) do
  print(("%5s %3d %8.2f"):format(tostring(k), byLevel[k].n, byLevel[k].mu)) end

-- 3. compare the groups
local mid = function(t) return t[math.floor(#t/2)+1] end
local nLo, nHi = ezr.adds(lo), ezr.adds(hi)
print(("\nlow  skill (1-2): n=%d mean=%.2f median=%s"):format(nLo.n, nLo.mu, ezr.show(mid(lo))))
print(("high skill (3-5): n=%d mean=%.2f median=%s"):format(nHi.n, nHi.mu, ezr.show(mid(hi))))
print(("cohen=%.2f cliffs=%.2f ks=%.2f"):format(
  ezr.cohen(lo, hi), ezr.cliffs(lo, hi), ezr.ks(lo, hi)))

local same = ezr.same(lo, hi)
local yes  = (not same) and nHi.mu > nLo.mu and mid(hi) > mid(lo)
print(("Statistically same? %s. Higher skill moves -> higher OVR? %s"):format(
  tostring(same), yes and "yes" or "no"))
print('{"verdict": "' .. (yes and "yes" or "no") .. '"}')
