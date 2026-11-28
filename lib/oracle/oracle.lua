-- The label oracle: the only way generated code may learn a player's goals.
--
--   local oracle = require"oracle"
--   oracle.label(i)  -> {["OVR+"]=74, ["Age-"]=21} for row i of
--                       data/scout1000.csv (rows count from 0). Asking
--                       again for the same row is free. A 51st different
--                       row raises an error "label budget of 50 spent".
--   oracle.spent()   -> how many different rows have been labelled.
--   oracle.model     -> plug into ezr: `tbl.model = oracle.model`. Then
--                       ezr's tbl:label(row) and tbl:disty(row) buy the
--                       goals of rows whose goals are "?" (ezr's own hook),
--                       counted against the same budget.
--
-- Goals cost money (course glossary, week 5: "you get fifty, ever"), so
-- every program run gets 50 labels, as in ezr (budget=50, check=5).
-- Each new label is written to a ledger: the file named by the ORACLE_LEDGER
-- environment variable (set by scripts/run_ladder.py), else <script>.labels.
-- The ledger is also READ before each new label, so a program that launches
-- another program shares the same 50 labels instead of getting 50 more.
local BUDGET = 50
local M = {}

local here = debug.getinfo(1, "S").source:sub(2):gsub("\\", "/"):gsub("[^/]*$", "")
local TRUTH = here .. "../../data/fifa1000.csv"
local rows, byx, seen, nseen = nil, nil, {}, 0

local function split(line,    t)
  t = {}
  for s in (line .. ","):gmatch("(.-),") do t[#t + 1] = s end
  return t end

local function key(xs,    t)
  t = {}
  for j, v in ipairs(xs) do t[j] = string.format("%.4f", tonumber(v)) end
  return table.concat(t, ",") end

local function load()
  if rows then return end
  rows, byx = {}, {}
  local head, ovr, age, xat
  for line in io.lines(TRUTH) do
    local t = split(line)
    if not head then
      head, xat = t, {}
      for j, name in ipairs(t) do
        if name == "OVR+" then ovr = j
        elseif name == "Age-" then age = j
        else xat[#xat + 1] = j end end
    else
      local xs = {}
      for _, j in ipairs(xat) do xs[#xs + 1] = t[j] end
      rows[#rows + 1] = {tonumber(t[ovr]), tonumber(t[age])}
      byx[key(xs)] = #rows - 1 end end end

local function ledger(    name)
  name = os.getenv("ORACLE_LEDGER")
  if name then return name end
  name = ((arg and arg[0]) or "run"):gsub("^.*[/\\]", ""):gsub("%.lua$", "")
  return name .. ".labels" end

local function sync(    f, s)
  f = io.open(ledger(), "r")
  if not f then return end
  s = f:read("*a"); f:close()
  for n in s:gmatch("%d+") do
    n = tonumber(n)
    if not seen[n] then seen[n], nseen = true, nseen + 1 end end end

local function record(    f, ids)
  ids = {}
  for i in pairs(seen) do ids[#ids + 1] = i end
  table.sort(ids)
  f = io.open(ledger(), "w")
  if f then f:write("[" .. table.concat(ids, ", ") .. "]"); f:close() end end

function M.label(i)
  load()
  i = math.floor(tonumber(i))
  if i < 0 or i >= #rows then error("no row " .. i .. " in scout1000.csv") end
  if not seen[i] then sync() end
  if not seen[i] then
    if nseen >= BUDGET then error("label budget of " .. BUDGET .. " spent") end
    seen[i], nseen = true, nseen + 1
    record() end
  return {["OVR+"] = rows[i + 1][1], ["Age-"] = rows[i + 1][2]} end

function M.spent() return nseen end

-- ezr calls model(xs, ny) with the row's x values, in header order, and
-- wants the goals back in header order (OVR+ first, then Age-).
function M.model(xs, ny)
  load()
  local i = byx[key(xs)]
  if not i then error("oracle: that row is not one of the 1,000 players") end
  local y = M.label(i)
  return {y["OVR+"], y["Age-"]} end

return M
