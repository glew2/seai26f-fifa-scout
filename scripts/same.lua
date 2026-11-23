-- Is the gap between two treatments real, or noise?
-- Run from the repo root:  lua scripts/same.lua [results/ladder.csv]
--
-- cohen, ks, cliffs and same are copied unchanged from the course's
-- src/ezr-lua/ezr.lua (txt/seai26f), with ezr's defaults:
--   same = cohen <= .35 and cliffs <= .195 and ks <= 1.36
-- "same" means the difference is noise; "DIFFERENT" means it is real.
-- Only the small helpers (sd, mean, csv reading) are written here.
-- Works on Lua 5.1 and later.

local abs, max, min, sqrt = math.abs, math.max, math.min, math.sqrt
local TINY = 1e-32

-- helpers: what ezr's adds() and NUM:div() provide (mean, sample sd)
local function adds(xs)
  local n, sum = #xs, 0
  for _, x in ipairs(xs) do sum = sum + x end
  local mu, m2 = sum / n, 0
  for _, x in ipairs(xs) do m2 = m2 + (x - mu)^2 end
  return {n = n, mu = mu,
          div = function() return n < 2 and 0 or sqrt(max(m2, 0) / (n - 1)) end} end

local function sorted(t)
  local u = {}; for i, v in ipairs(t) do u[i] = v end
  table.sort(u); return u end

-- from ezr.lua -------------------------------------------------------
function cohen(xs,ys,    x,y,n,m,sd)
  x, y = adds(xs), adds(ys)
  n, m = x.n, y.n
  sd = sqrt(((n-1)*x:div()^2 + (m-1)*y:div()^2)/(n+m-2))
  return abs(x.mu - y.mu) / (sd + TINY) end

function ks(xs,ys,    nx,ny,d,p,q,v)
  nx, ny  = #xs, #ys
  d, p, q = 0, 0, 0
  while p < nx and q < ny do
    v = min(xs[p+1], ys[q+1])
    while p < nx and xs[p+1] == v do p = p + 1 end
    while q < ny and ys[q+1] == v do q = q + 1 end
    d = max(d, abs(p / nx - q / ny)) end
  return d / ((nx + ny) / (nx * ny)) ^ 0.5 end

function cliffs(xs,ys,    gt,lt,j,k)
  gt, lt, j, k = 0, 0, 0, 0
  for _, x in ipairs(xs) do
    while j < #ys and ys[j+1] <  x do j = j + 1; k = j end
    while k < #ys and ys[k+1] == x do k = k + 1 end
    gt = gt + j; lt = lt + #ys - k end
  return abs(gt - lt) / (#xs * #ys) end

function same(xsort,ysort,Cohen,Ks,Cliffs)
  return cohen( xsort,ysort) <= (Cohen  or .35)
     and cliffs(xsort,ysort) <= (Cliffs or .195)
     and ks(    xsort,ysort) <= (Ks     or 1.36) end
-- end of ezr.lua code ------------------------------------------------

-- read results/ladder.csv: new_loc per treatment, step, and run total
local file = arg[1] or "results/ladder.csv"
local loc, total, cols = {}, {}, nil
for line in io.lines(file) do
  local f = {}
  -- the "ask" column may hold commas inside quotes; drop quoted text first
  line = line:gsub('"[^"]*"', "x")
  for v in (line .. ","):gmatch("([^,]*),") do f[#f + 1] = v end
  if not cols then cols = {}; for i, c in ipairs(f) do cols[c] = i end
  else
    local t, r, s = f[cols.treatment], f[cols.run], tonumber(f[cols.step])
    local n = tonumber(f[cols.new_loc])
    loc[t] = loc[t] or {}; loc[t][s] = loc[t][s] or {}
    table.insert(loc[t][s], n)
    total[t] = total[t] or {}; total[t][r] = (total[t][r] or 0) + n end end

local function list(d) local o = {}; for _, v in pairs(d) do o[#o+1] = v end; return o end
local function fmt(xs) local o = {}; for i, x in ipairs(xs) do o[i] = string.format("%d", x) end
  return table.concat(o, " ") end

local function row(label, a, b)
  a, b = sorted(a), sorted(b)
  print(string.format("%-26s %-16s %-16s %5.2f %5.2f %5.2f  %s", label, fmt(a), fmt(b),
        cohen(a, b), cliffs(a, b), ks(a, b), same(a, b) and "same" or "DIFFERENT")) end

local head = string.format("%-26s %-16s %-16s %5s %5s %5s  %s",
             "comparison", "A", "B", "cohen", "cliff", "ks", "verdict")
print("thresholds: same if cohen <= 0.35 and cliffs <= 0.195 and ks <= 1.36\n")
print("1. t1 (A) vs t2 (B), new lines per step"); print(head)
local steps = {}; for s in pairs(loc.t1 or {}) do steps[#steps + 1] = s end; table.sort(steps)
for _, s in ipairs(steps) do
  if loc.t2 and loc.t2[s] then row("step " .. s, loc.t1[s], loc.t2[s]) end end
print(); print("2. t1 (A) vs t2 (B), total new lines per run"); print(head)
row("whole ladder", list(total.t1), list(total.t2))
print(); print("3. does each treatment shrink? first step (A) vs last step (B)"); print(head)
for _, t in ipairs({"t1", "t2"}) do
  if loc[t] then row(t .. " step 1 vs " .. steps[#steps], loc[t][1], loc[t][steps[#steps]]) end end
