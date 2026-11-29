-- step10.lua: "Does our scouting method beat just picking players at random?"
-- Plan (at most 50 labels in total):
--  1. OUR METHOD (30 labels): ezr active learning (acquirer) buys 22
--     labels, a tree learnt from them ranks the unlabelled players, and
--     the top 8 of that ranking get the next 8 labels. The best 10
--     labelled players (by distance to heaven: high OVR, low Age) are
--     the method's picks.
--  2. RANDOM BASELINE (the other 20 labels): 20 players drawn at random
--     from the whole file. Already-labelled players cost nothing and
--     stay in the sample, so it remains an unbiased random sample.
--  3. All players are scored on ONE scale (d2h, computed after every
--     label is in). Lower d2h is better. Two comparisons:
--     a. Our 10 picks vs random players. Uses ezr's cohen + cliffs + ks
--        "same" test and the mean d2h.
--     b. A fairer budget-matched baseline. "Label 30 random players and
--        keep the best 10" is simulated 2000 times by bootstrap from the
--        random sample. We count how often our picks beat it.
--  Verdict "yes" if our picks are better on average, statistically
--  different from random players, and beat the budget-matched random
--  baseline in at least 80% of the bootstraps.
local ezr    = require"ezr"
local oracle = require"oracle"

local PATH   = "../../../data/scout1000.csv"
local BUDGET = 50
local ACQ    = 22
local CHECK  = 8
local NRAND  = 20
local NPICK  = 10
local BOOTS  = 2000

ezr.srand(ezr.the.seed)

-- load ----------------------------------------------------------------
local rows, idx, header = {}, {}, nil
for r in ezr.csv(PATH) do
  if not header then header = r
  else rows[#rows+1] = r; idx[r] = #rows - 1 end end

local tbl = ezr.Tbl({header})
for _, r in ipairs(rows) do tbl:add(r) end
tbl.model = oracle.model
local OVR, AGE
for _, c in ipairs(tbl.cols.y) do
  if c.name == "OVR+" then OVR = c.at end
  if c.name == "Age-" then AGE = c.at end end
print(("loaded %d players, %d free columns"):format(#rows, #tbl.cols.x))

-- 1. our method ---------------------------------------------------------
local lab = tbl:acquirer(ACQ)
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local tree = ezr.Tree(tbl, lab)
local pool = {}
for _, r in ipairs(rows) do if not seen[r] then pool[#pool+1] = r end end
pool = ezr.keysort(pool, function(r) return tree:leaf(tbl, r) end)
for j = 1, math.min(CHECK, #pool) do
  if oracle.spent() < BUDGET - NRAND then
    tbl:disty(pool[j]); seen[pool[j]] = true; lab[#lab+1] = pool[j] end end
local methodSpent = oracle.spent()
print(("our method: %d labels (%d active learning, %d tree-guided)")
  :format(methodSpent, #lab - CHECK, CHECK))

-- 2. random baseline ----------------------------------------------------
local rnd = {}
for _, r in ipairs(ezr.shuffle(rows)) do
  if #rnd >= NRAND then break end
  local free = r[OVR] ~= "?"
  if free or oracle.spent() < BUDGET then
    tbl:disty(r); rnd[#rnd+1] = r end end
assert(oracle.spent() <= BUDGET, "over budget")
print(("random baseline: %d random players (%d new labels)")
  :format(#rnd, oracle.spent() - methodSpent))
print(("total labels spent: %d"):format(oracle.spent()))

-- 3. one common scale ---------------------------------------------------
local D2H = {}
local function d2h(r)
  if D2H[r] == nil then D2H[r] = tbl:disty(r) end
  return D2H[r] end
for _, r in ipairs(lab) do d2h(r) end
for _, r in ipairs(rnd) do d2h(r) end
assert(oracle.spent() <= BUDGET, "over budget")

local best = ezr.keysort(lab, d2h)
local picks = ezr.slice(best, 1, NPICK)

print("\nour picks (best first):")
print(("  %4s %6s %5s %5s %6s"):format("rank", "row", "OVR", "Age", "d2h"))
for j, r in ipairs(picks) do
  print(("  %4d %6d %5s %5s %6.3f"):format(
    j, idx[r], tostring(r[OVR]), tostring(r[AGE]), d2h(r))) end

local function stats(rs, f)
  return ezr.adds(ezr.map(rs, f)) end
local pD = ezr.map(picks, d2h)
local rD = ezr.map(rnd, d2h)
local pS, rS = ezr.adds(pD), ezr.adds(rD)
local pO, pA = stats(picks, function(r) return r[OVR] end),
               stats(picks, function(r) return r[AGE] end)
local rO, rA = stats(rnd, function(r) return r[OVR] end),
               stats(rnd, function(r) return r[AGE] end)

print("\ncomparison (lower d2h = closer to high-OVR, young):")
print(("  %-22s %4s %7s %7s %7s"):format("group", "n", "d2h", "OVR", "Age"))
print(("  %-22s %4d %7.3f %7.1f %7.1f"):format("our picks", #picks, pS.mu, pO.mu, pA.mu))
print(("  %-22s %4d %7.3f %7.1f %7.1f"):format("random players", #rnd, rS.mu, rO.mu, rA.mu))

-- 3a. picks vs random players
local ps, rs = ezr.sorted(pD), ezr.sorted(rD)
local better = pS.mu < rS.mu
local differ = not ezr.same(ps, rs)
print(("\n(a) picks vs random players: cohen d %.2f, cliffs delta %.2f, ks %.2f -> %s")
  :format(ezr.cohen(ps, rs), ezr.cliffs(ps, rs), ezr.ks(ps, rs),
          differ and "different" or "statistically the same"))

-- 3b. budget-matched random: label methodSpent random players, keep best 10
local wins, sumB = 0, 0
for _ = 1, BOOTS do
  local draw = {}
  for k = 1, methodSpent do draw[k] = rD[ezr.rand(#rD)] end
  table.sort(draw)
  local s = 0
  for k = 1, NPICK do s = s + draw[k] end
  s = s / NPICK
  sumB = sumB + s
  if pS.mu < s then wins = wins + 1 end end
local winRate = wins / BOOTS
print(("(b) budget-matched random (%d random labels, keep best %d): mean d2h %.3f")
  :format(methodSpent, NPICK, sumB / BOOTS))
print(("    our picks beat it in %.0f%% of %d bootstraps")
  :format(100 * winRate, BOOTS))

-- verdict -----------------------------------------------------------------
local yes = better and differ and winRate >= 0.8
print(("\nAnswer: %s"):format(yes
  and "YES - our method finds clearly better young players than random picking."
  or  "NO - on this evidence our method does not reliably beat random picking."))

local out = {}
for _, r in ipairs(picks) do out[#out+1] = tostring(idx[r]) end
print('{"verdict": "' .. (yes and "yes" or "no") .. '", "picks": [' ..
      table.concat(out, ", ") .. ']}')
