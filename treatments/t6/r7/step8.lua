-- step8.lua: "Which one stat should this youngster work on to raise his rating the most?"
-- Reuses step2: its 50 labels and its local ridge. For each youngster, raise one
-- stat at a time by 5 points and keep the stat that lifts the estimate most.
local ezr    = require"ezr"
local oracle = require"oracle"

-- 1. run step2 quietly; each time it prints, note its locals
local s, say = {}, print
print = function()
  local i = 1
  while true do
    local k, v = debug.getlocal(2, i)
    if not k then break end
    s[k], i = v, i + 1 end end
require"step2"
print = say

local tbl, at = s.tbl, s.at

-- PAC, SHO, etc are summaries of other stats, so they are not things to train.
-- Take them out of the model so the credit goes to the detailed stats.
local summary = {PAC=true, SHO=true, PAS=true, DRI=true, DEF=true, PHY=true}
for j = #s.outCols, 1, -1 do
  if summary[s.outCols[j].name] then table.remove(s.outCols, j) end end
local fixed = {["Weak foot"]=true, ["Skill moves"]=true}

-- 2. what-if, one youngster at a time
local h = math.min(s.h, 0.3) -- lean on players similar to him
local json = {}
print(("Labels bought: %d.\n"):format(oracle.spent()))
print(" row  est.OVR  work on               now  est.gain for +5")
for _, n in ipairs{8, 263, 311, 398, 433, 443, 466, 477, 501, 899} do
  local q = tbl.rows[n + 1]
  -- keep the similarity weights fixed at who he is today
  tbl.distx = function(t, _, r) return ezr.TBL.distx(t, q, r) end
  local now, gk = s.guess(q, s.lab, h, s.lambda), s.keeper(q)
  local best = ezr.least()
  for _, c in ipairs(gk and s.gkCols or s.outCols) do
    if not fixed[c.name] and q[c.at] ~= "?" and q[c.at] < 99 then
      local r = ezr.copy(q)
      r[c.at] = math.min(99, r[c.at] + 5)
      if gk then r[at["PAC"]] = r[at["GK Diving"]] end -- stay a keeper
      best{now - s.guess(r, s.lab, h, s.lambda), c} end end
  tbl.distx = nil
  local loss, c = unpack(best())
  print(("%4d  %7.1f  %-20s %4d  %+.2f"):format(n, now, c.name, q[c.at], -loss))
  ezr.push(json, ('"%d": "%s"'):format(n, c.name)) end

print("\nThese are estimates from a small sample of similar and typical players.")
print("They show which stats go with a higher rating, not a proven effect of training.")

print('{"advice": {' .. table.concat(json, ", ") .. '}}')
