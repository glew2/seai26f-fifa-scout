-- step2.lua: "Guess a player's overall rating from his stats"
-- Pick 50 diverse players from the free columns (greedy farthest-point),
-- buy their goals from the oracle, grow an ezr Tree on OVR+ alone, and
-- use its leaf means to guess OVR+ for each new player in guess_reports.csv.
-- (step1.lua is a script that spends its own labels, so we reuse ezr
-- directly instead of requiring it.)
local ezr    = require"ezr"
local oracle = require"oracle"

local t   = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
local ovr = t.cols.y[1].name == "OVR+" and t.cols.y[1] or t.cols.y[2]
local age = ovr == t.cols.y[1] and t.cols.y[2] or t.cols.y[1]

-- greedy farthest-point sampling: 50 players that cover the x space
local pick, near = {}, {}
local function take(j,    r)
  pick[#pick+1] = j
  r = t.rows[j]
  for k, s in ipairs(t.rows) do
    local d = t:distx(r, s)
    if near[k] == nil or d < near[k] then near[k] = d end end end
take(ezr.rand(#t.rows))
while #pick < 50 do
  local bj, bd = nil, -1
  for k = 1, #t.rows do if near[k] > bd then bj, bd = k, near[k] end end
  take(bj) end

-- buy the goals
local lab = {}
for _, j in ipairs(pick) do
  local r, y = t.rows[j], oracle.label(j - 1)
  r[ovr.at], r[age.at] = y["OVR+"], y["Age-"]
  lab[#lab+1] = r end
local tl = t:clone(lab)

-- tree on OVR+ only
local tree = ezr.Tree(tl, lab, function(r) return r[ovr.at] end)
tree:show(tl)
print(("\nlabels spent: %d"):format(oracle.spent()))

-- guess the new players
local src, guesses = ezr.csv("../../../data/guess_reports.csv"), {}
src() -- header
for r in src do
  guesses[#guesses+1] = ezr.round(tree:leaf(tl, r), 2) end
print(("guessed %d players, mean OVR %.2f"):format(#guesses,
      ezr.adds(guesses).mu))
print('{"guesses": [' .. table.concat(ezr.map(guesses, tostring), ", ") .. ']}')
