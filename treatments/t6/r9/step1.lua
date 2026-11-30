-- step1.lua: "Find me unusually good young players"
-- Label 40 rows by ezr's active learner, grow a tree on them, use it
-- to rank all unlabelled rows, buy the top 10 of that ranking, then
-- report the 10 best labelled rows by distance to heaven
-- (high OVR+, low Age-). Total spend: 40 + 10 = 50 labels.
local ezr    = require"ezr"
local oracle = require"oracle"

local FILE, BUDGET, CHECK = "../../../data/scout1000.csv", 50, 10

-- load: keep row -> row-number (0-based data rows)
local src, rows, idx = ezr.csv(FILE), {}, {}
local tbl = ezr.Tbl{src()}
for r in src do idx[ezr.push(rows, r)] = #rows - 1; tbl:add(r) end
tbl.model = oracle.model

-- 1. active learning on the whole pool
ezr.srand(ezr.the.seed)
local lab = tbl:acquirer(BUDGET - CHECK)

-- 2. tree on the labels; rank the unlabelled rows by its guess
local seen = {}
for _, r in ipairs(lab) do seen[r] = true end
local t = ezr.Tree(tbl, lab)
t:show(tbl)
local rest = {}
for _, r in ipairs(tbl.rows) do if not seen[r] then ezr.push(rest, r) end end
local guess = function(r) return t:leaf(tbl, r) end
for _, r in ipairs(ezr.slice(ezr.keysort(rest, guess), 1, CHECK)) do
  ezr.push(lab, r) end

-- 3. best labelled rows (buys the 10 checks via disty)
local best = ezr.slice(ezr.keysort(lab, tbl:Y()), 1, 10)

local ovr, age = tbl.cols.y[1], tbl.cols.y[2]
print(("\n%5s %6s %6s %6s"):format("row", ovr.name, age.name, "d2h"))
local picks = {}
for _, r in ipairs(best) do
  ezr.push(picks, idx[r])
  print(("%5d %6s %6s %6.3f"):format(idx[r], ezr.show(r[ovr.at]),
        ezr.show(r[age.at]), tbl:disty(r))) end
print("labels spent: " .. oracle.spent())
print('{"picks": [' .. table.concat(picks, ", ") .. ']}')
