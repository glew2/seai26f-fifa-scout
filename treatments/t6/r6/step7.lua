-- step7.lua: "Show me the best trade-offs between how good a player is and how young he is"
-- The answer is the Pareto front: players where nobody else is both at least as
-- good and at least as young (and strictly better on one). Spend 20 labels on
-- active learning (as in step1), then 30, one at a time, on the players whose
-- guessed OVR and age look most likely to push that front outwards.
-- (Earlier steps are scripts with no functions to call, so we reuse ezr and oracle.)
local ezr    = require"ezr"
local oracle = require"oracle"

ezr.srand(ezr.the.seed)
local tbl = ezr.Tbl(ezr.csv("../../../data/scout1000.csv"))
tbl.model = oracle.model
local ovr, age = tbl.cols.y[1], tbl.cols.y[2]

local id = {}
for n, row in ipairs(tbl.rows) do id[row] = n - 1 end

local lab = tbl:acquirer(20)
local seen = {}
for _, row in ipairs(lab) do seen[row] = true end

local function front(rows)
  local out = {}
  for _, p in ipairs(rows) do
    local beaten = false
    for _, q in ipairs(rows) do
      if q[ovr.at] >= p[ovr.at] and q[age.at] <= p[age.at] and
         (q[ovr.at] > p[ovr.at] or q[age.at] < p[age.at]) then
        beaten = true
        break end end
    if not beaten then ezr.push(out, p) end end
  return out end

-- Each row's 5 nearest labelled players, updated as new labels arrive
local near, done = {}, 0
local function update()
  for j = done + 1, #lab do
    for _, row in ipairs(tbl.rows) do
      if not seen[row] then
        near[row] = near[row] or {}
        local list, d = near[row], tbl:distx(row, lab[j])
        local at = 1
        while list[at] and list[at].d <= d do at = at + 1 end
        table.insert(list, at, {d=d, row=lab[j]})
        list[6] = nil end end end
  done = #lab end

local function guess(row)
  local o, a, ws = 0, 0, 0
  for _, n in ipairs(near[row]) do
    local w = 1 / (n.d^2 + 1e-6)
    o, a, ws = o + w * n.row[ovr.at], a + w * n.row[age.at], ws + w end
  return o / ws, a / ws end

while #lab < 50 do
  update()
  local now = front(lab)
  local pick, high = nil, -math.huge
  for _, row in ipairs(tbl.rows) do
    if not seen[row] then
      local o, a = guess(row)
      local gain = math.huge
      for _, f in ipairs(now) do
        gain = math.min(gain, math.max((o - f[ovr.at]) / (ovr:div() + 1e-6),
                                       (f[age.at] - a) / (age:div() + 1e-6))) end
      -- bonus for being unlike anyone labelled, where guesses are least sure
      local score = gain + near[row][1].d
      if score > high then pick, high = row, score end end end
  tbl:label(pick)
  seen[pick] = true
  ezr.push(lab, pick) end

local best = ezr.keysort(front(lab), function(r)
  return r[age.at] * 1000 + r[ovr.at] end)

print(("Best trade-offs between rating and youth (%d labels spent)"):format(oracle.spent()))
print("Among the labelled players, nobody beats these on both counts.")
print("Unlabelled players could still beat some of them.\n")
print("  row  Age  OVR")
local picks = {}
for _, row in ipairs(best) do
  ezr.push(picks, id[row])
  print(("%5d %4d %4d"):format(id[row], row[age.at], row[ovr.at])) end

print('{"front": [' .. table.concat(picks, ", ") .. ']}')
