#!/usr/bin/env python3
"""
/**
 * eg6.py: Python port of ezr-eg6.lua's --same, --ranks, --dominate,
 * --fronts and --wins demos.
 *
 * Earlier weeks are doing the heavy lifting again: Tbl and disty from
 * eg2, shuffle and some from eg3, Tree from eg4, acquirer from eg5.
 * What is new here is the statistics, plus dominates, which is the
 * only thing this week that compares two rows instead of two samples.
 */
"""
import argparse
from math import floor, sqrt

import eg2, eg3, eg5
from eg2 import TINY, Num, Tbl, csv, show
from eg3 import some
from eg5 import acquirer
from rand import rand, srand

the = eg2.the          # still the one settings object everybody reads

#### three ways to ask "is that gap real?" ###################################
"""
/**
 * Three cheap tests, and they disagree on purpose.
 *
 * cohen looks at the means: how many pooled standard deviations apart
 * are these two bags? cliffs looks at the ranks: if you paired every x
 * with every y, how lopsided would the wins be? ks looks at the
 * shapes: walk both cdfs and find the widest vertical gap.
 *
 * A method that fools one of them rarely fools all three, which is the
 * whole reason `same` demands a clean sweep before it will say two
 * samples are the same thing.
 *
 * cliffs and ks both assume their inputs are already sorted. They walk
 * the two lists with pointers that only ever move forward, which is
 * what keeps them linear instead of quadratic.
 */
"""

def cohen(xs, ys):
  "Mean gap, measured in pooled standard deviations."
  x, y = Num(), Num()
  for v in xs: x.add(v)
  for v in ys: y.add(v)
  n, m = x.n, y.n
  sd = sqrt(((n - 1) * x.div() ** 2
             + (m - 1) * y.div() ** 2) / (n + m - 2))
  return abs(x.mu - y.mu) / (sd + TINY)

def ks(xs, ys):
  "Widest gap between the two cdfs, in critical units. Sorted lists in."
  nx, ny = len(xs), len(ys)
  d = p = q = 0
  while p < nx and q < ny:
    v = min(xs[p], ys[q])              # next distinct value, either side
    while p < nx and xs[p] == v: p += 1   # consume every copy of it
    while q < ny and ys[q] == v: q += 1
    d = max(d, abs(p / nx - q / ny))
  return d / ((nx + ny) / (nx * ny)) ** 0.5

def cliffs(xs, ys):
  """
  /**
   * Rank imbalance, 0..1. As x climbs, j counts the ys strictly below
   * it and k the ys at or below it. Neither pointer ever walks back,
   * so one sweep settles every pair without comparing them one by one.
   */
  """
  gt = lt = j = k = 0
  for x in xs:
    while j < len(ys) and ys[j] <  x: j += 1; k = j
    while k < len(ys) and ys[k] == x: k += 1
    gt, lt = gt + j, lt + len(ys) - k
  return abs(gt - lt) / (len(xs) * len(ys))

def same(xsort, ysort, Cohen=None, Ks=None, Cliffs=None):
  """
  /**
   * All three have to agree before two samples count as the same. The
   * `and` is lazy, so a test that says "these differ" ends the whole
   * thing on the spot and the rest never run. See question 6 for which
   * order that makes cheapest.
   */
  """
  return (cohen(xsort, ysort)  <= (0.35  if Cohen  is None else Cohen)
      and cliffs(xsort, ysort) <= (0.195 if Cliffs is None else Cliffs)
      and ks(xsort, ysort)     <= (1.36  if Ks     is None else Ks))

def ranks(d, big=False):
  """
  /**
   * Turn a bag of treatments into the table a paper actually prints.
   * Sort by median, walk down the list, and hand out a new rank only
   * when a treatment is not `same` as the one holding the current
   * rank. Ties share a number, so rank 0 comes back as a set of
   * winners rather than a single name, which is usually the honest
   * answer.
   *
   * Note that `best` tracks the representative of the current rank,
   * not simply the previous treatment. Comparing against the previous
   * one instead would let a rank drift sideways, one small step at a
   * time, until its two ends are nothing alike.
   */
  """
  mid  = lambda t: t[len(t) // 2]
  dd   = {k: sorted(v) for k, v in d.items()}
  sign = -1 if big else 1
  out, win, rank, best = {}, [], -1, None
  for k in sorted(sorted(dd), key=lambda k: sign * mid(dd[k])):
    if best is None or not same(dd[best], dd[k]):
      rank, best = rank + 1, k
    if rank == 0: win.append(k)
    out[k] = rank
  return {"winners": win, "ranks": out}

#### comparing rows instead of samples #######################################
"""
/**
 * dominates is the multi-goal comparison with no weights anywhere in
 * it. a beats b when a is no worse on every goal and better on at
 * least one. No thumb on the scale, no "mpg is twice as important as
 * weight", nothing to argue about.
 *
 * The catch is that most pairs come back with no answer at all, which
 * is why the non-dominated rows form a front rather than producing a
 * winner, and ultimately why disty exists.
 */
"""

def dominates(i, r1, r2):
  "True when r1 is no worse on all goals and better on at least one."
  if getattr(i, "model", None) is not None:
    i.disty(r1); i.disty(r2)          # goals that do not exist yet get bought
  better = worse = False
  for y in i.cols.y:
    d1 = abs(y.norm(r1[y.at]) - y.heaven)
    d2 = abs(y.norm(r2[y.at]) - y.heaven)
    if d1 < d2: better = True
    if d1 > d2: worse  = True
  return better and not worse

Tbl.dominates = dominates

def wins(i, rows=None):
  """
  /**
   * A score a stranger can read without a stats degree. 100 means you
   * found the best row in the pool, 0 means you did no better than the
   * median row, and anything negative means you would have been better
   * off not bothering.
   */
  """
  ys = sorted(map(i.Y(), rows if rows is not None else i.rows))
  lo, b4 = ys[0], ys[len(ys) // 2]
  return lambda r: max(-100, min(100,
                       100 * (1 - (i.disty(r) - lo) / (b4 - lo + TINY))))

Tbl.wins = wins

#### demos ###################################################################

def _b(x):
  "Lua prints booleans lowercase; match that so the diffs stay clean."
  return "true" if x else "false"

def bag(n, add=0):
  "n numbers in 0..1, each shifted by `add`."
  return sorted(rand() + add for _ in range(n))

def again(xs, e, add=0):
  "The same bag read by a shakier instrument: every value jiggled by +/- e."
  return sorted(v + add + e * (2 * rand() - 1) for v in xs)

def test_same():
  "three tests; all must agree before 'same'"
  xs = bag(256)
  ys, zs = again(xs, 0.02), again(xs, 0.02, 0.3)
  print("x vs y: cohen %.2f cliffs %.2f ks %.2f -> same=%s"
        % (cohen(xs, ys), cliffs(xs, ys), ks(xs, ys), _b(same(xs, ys))))
  print("x vs z: cohen %.2f cliffs %.2f ks %.2f -> same=%s"
        % (cohen(xs, zs), cliffs(xs, zs), ks(xs, zs), _b(same(xs, zs))))
  assert same(xs, ys)             # noise is not news
  assert not same(xs, zs)         # but a real gap is

def test_ranks():
  "rank treatments; same-as-above shares a rank"
  xs = bag(256)
  d  = {"a": xs,                      "b": again(xs, 0.02),
        "c": again(xs, 0.02, 0.25),   "d": again(xs, 0.02, 0.6)}
  r = ranks(d)
  print("ranks: " + show(r["ranks"]))
  print("rank 0: " + show(sorted(r["winners"])))
  assert len(r["winners"]) == 2                     # a and b tie
  assert r["ranks"]["a"] == 0 and r["ranks"]["b"] == 0
  assert r["ranks"]["c"] > 0 and r["ranks"]["d"] > r["ranks"]["c"]

def test_dominate():
  "pairwise domination; and how often it ties"
  t = Tbl(csv())
  y = t.Y()
  n = tie = 0
  for _ in range(64):
    a = t.rows[rand(len(t.rows)) - 1]
    b = t.rows[rand(len(t.rows)) - 1]
    if   t.dominates(a, b): w = y(a) < y(b)
    elif t.dominates(b, a): w = y(b) < y(a)
    else: w, tie = True, tie + 1
    if w: n += 1
  print("dominate agrees with disty %s/64; indecisive on %s pairs" % (n, tie))
  assert n == 64        # when it speaks, it agrees with disty
  assert tie > 0        # but often it will not speak

def test_fronts():
  "the non-dominated front, vs the disty ranking"
  t    = Tbl(csv())
  pool = some(t.rows, 64)
  front, rest = [], []
  for r in pool:
    ok = not any(t.dominates(r2, r) for r2 in pool)
    (front if ok else rest).append(r)
  def mu(rows):
    n = Num()
    for r in rows: n.add(t.Y()(r))
    return n.mu
  print("front %s of %s rows: mean disty %.3f vs %.3f"
        % (len(front), len(pool), mu(front), mu(rest)))
  assert len(front) >= 1 and len(front) < len(pool)
  assert mu(front) < mu(rest)                  # front is the good end
  for r in front:                              # and nothing beats it
    for r2 in pool: assert not t.dominates(r2, r)

def test_wins():
  "grade a search: 100 = best, 0 = median row"
  t   = Tbl(csv())
  lab = acquirer(t, the.budget - the.check)
  W   = t.wins()
  w   = W(lab[0])
  w2  = W(t.rows[rand(len(t.rows)) - 1])
  print("acquire wins %.0f (%s labels of %s rows); a random row wins %.0f"
        % (w, len(lab), len(t.rows), w2))
  assert -100 <= w <= 100
  assert w > 50         # a good search lands near the best
  assert w > w2         # and beats a lucky dip

EGS = {"--dominate": test_dominate, "--fronts": test_fronts,
       "--ranks": test_ranks, "--same": test_same, "--wins": test_wins}

if __name__ == "__main__":
  p = argparse.ArgumentParser()
  for k, v in (("--p", the.p), ("--few", the.few), ("--stop", the.stop),
               ("--leaf", the.leaf), ("--maxd", the.maxd),
               ("--budget", the.budget), ("--check", the.check),
               ("--more", the.more), ("--seed", the.seed),
               ("--round", the.round)):
    p.add_argument(k, type=int, default=v)
  p.add_argument("--keepf", type=float, default=the.keepf)
  p.add_argument("--file", type=str, default=the.file)
  for k in EGS: p.add_argument(k, action="store_true")
  p.add_argument("--all", action="store_true")
  p.parse_args(namespace=the)
  want = [k for k in sorted(EGS) if getattr(the, k[2:])] or \
         (sorted(EGS) if the.all else [])
  bad = 0
  for k in want:
    srand(the.seed)                      # ezr-lib's run(): one seeded eg
    try: EGS[k]()
    except AssertionError as e: bad += 1; print(f"{k} FAILED: {e!r}")
  if the.all: print(f"failures: {bad}"); assert bad == 0
