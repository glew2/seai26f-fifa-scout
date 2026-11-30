-- step9.lua: "Spot a player whose stats look like a data entry error"
-- No labels needed: the free columns of scout1000 are the yardstick.
-- For each suspect report, find its K nearest scout1000 players (ezr's
-- distx over the free columns, as in step2's guess) and, column by
-- column, ask how far the report's value sits from those neighbours'
-- mean, in pool standard deviations (ezr's NUM:div). A typo shows up
-- as one cell far from what similar players have. A cell that is not
-- a number at all is the most suspicious of all. Reports are ranked by
-- their worst cell. Earlier steps are scripts that spend labels when
-- run, so this file reuses their load recipe instead of requiring them.
-- Total spend: 0 labels.
local ezr = require"ezr"

local FILE, SUS, K = "../../../data/scout1000.csv", "../../../data/suspect_reports.csv", 5

-- load (as in step1)
local src, rows = ezr.csv(FILE), {}
local tbl = ezr.Tbl{src()}
for r in src do tbl:add(ezr.push(rows, r)) end

-- score one report: worst cell, in sd units from its neighbours' mean
local function score(r)
  local clean = {}
  for _, c in ipairs(tbl.cols.all) do
    local v = r[c.at]
    clean[c.at] = (type(v) == "number") and v or "?" end
  local near = ezr.slice(ezr.keysort(rows,
                 function(z) return tbl:distx(clean, z) end), 1, K)
  local worst = {z=-1}
  for _, c in ipairs(tbl.cols.x) do
    local v, z, m = r[c.at], 0, nil
    if v == nil or (v ~= "?" and type(v) ~= "number") then
      z = math.huge
    elseif v ~= "?" then
      local n = ezr.Num()
      for _, q in ipairs(near) do
        if q[c.at] ~= "?" then n:add(q[c.at]) end end
      if n.n > 0 then
        m = n.mu
        z = math.abs(v - m) / (c:div() + 1e-9) end end
    if z > worst.z then worst = {z=z, name=c.name, v=v, m=m} end end
  return worst end

-- check every suspect report
local s = ezr.csv(SUS); s()  -- skip header
local all, j = {}, -1
for r in s do
  j = j + 1
  local w = score(r)
  w.row = j
  ezr.push(all, w) end
all = ezr.keysort(all, function(w) return -w.z end)

-- report
print(("checked %d reports against %d scouted players (0 labels spent)")
      :format(#all, #rows))
print(("\n%5s %-20s %8s %10s %8s"):format("row", "worst column", "value", "nbr mean", "sd off"))
local out = {}
for k = 1, math.min(10, #all) do
  local w = all[k]
  ezr.push(out, w.row)
  print(("%5d %-20s %8s %10s %8s"):format(w.row, tostring(w.name),
        tostring(w.v), w.m and ("%.1f"):format(w.m) or "-",
        w.z == math.huge and "inf" or ("%.1f"):format(w.z))) end
print('{"suspects": [' .. table.concat(out, ", ") .. ']}')
