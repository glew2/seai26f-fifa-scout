#!/usr/bin/env python3
"""
/**
 * eg4.py: Python port of ezr-eg4.lua's --cuts, --show, --tree and --why
 * demos. Tbl, distx and disty come from week 2 (eg2.py); clone comes
 * from week 3 (eg3.py). New this week: val, big, the three cuts
 * functions, bestcut, divide, least, and the TREE node with its walk,
 * sides, leaf, leaves, gstr and show.
 *
 * Everything else (sorting, dict grouping, joining, formatting) uses
 * Python builtins.
 */
"""
import argparse, sys
from math import inf

import eg2, eg3
from eg2 import TINY, Num, Sym, Tbl, csv, show
from eg3 import clone
from rand import srand

the = eg2.the          # the one settings object every module reads
the.leaf = 3           # tree: min rows in one leaf
the.maxd = 4           # tree: max depth

UP, DOWN = "▲", "▼"

#### columns, continued ######################################################
"""
/**
 * ezr.lua puts these four on NUM and SYM, but weeks 2 and 3 never
 * reached them, so they are attached to last week's classes here
 * instead of forking a second copy of Num and Sym.
 *
 * __sub__ is the subtraction algebra from week 1: a summary can be
 * taken apart as cheaply as it was built. That is what lets NUM.cuts
 * score every cut of a column in one pass, because the right-hand side
 * of a cut is just `tot - here`. Only the NUM half is here: the y
 * summary is always a Num, so SYM.__sub never runs in these demos.
 *
 * holds answers "is this cell on the yes side of this cut?". An
 * unknown cell says yes to everything, so no row is ever lost.
 */
"""

def _num_sub(i, j):
  n = i.n - j.n
  if n < 1: return Num(i.name, i.at)
  d = j.mu - i.mu
  out = Num(i.name, i.at)
  out.n, out.mu = n, (i.n * i.mu - j.n * j.mu) / n
  out.m2 = max(0, i.m2 - j.m2 - d * d * i.n * j.n / n)
  out.heaven = i.heaven
  return out

Num.__sub__ = _num_sub
Num.holds   = lambda i, x, v: x == "?" or x <= v     # numbers: a threshold
Sym.holds   = lambda i, x, v: x == "?" or x == v     # symbols: equality

#### discretize ##############################################################
"""
/**
 * Good cuts are places where splitting x most purifies some y summary.
 * Every candidate goes to one `least` closure, so no cut list is built.
 */
"""

def least():
  """
  /**
   * Min-so-far reducer: f([val, ..]) offers, f() reads the champion.
   * The winner rides in the closure; a strict < keeps the first tie.
   */
  """
  lo = None
  def f(x=None):
    nonlocal lo
    if x is not None and (lo is None or x[0] < lo[0]): lo = x
    return lo
  return f

def val(a, b):
  "Mean diversity of two summaries, weighted by their sizes."
  return (a.div() * a.n + b.div() * b.n) / (a.n + b.n + TINY)

def big(lo, n):
  "True when both sides of a cut hold at least the.leaf rows."
  return the.leaf <= lo <= n - the.leaf

def sym_cuts(c, xy, tot, acc, best):
  "One cut per key; each is offered to best."
  d = {}
  for x, y in xy:
    if x not in d: d[x] = acc()
    d[x].add(y)
  if len(d) > 1:
    for k, v in d.items():
      if big(v.n, len(xy)): best([val(v, tot - v), c.at, k])

def num_cuts(c, xy, tot, acc, best):
  """
  /**
   * Cuts between each distinct, sorted x. One pass: the left summary
   * grows a row at a time and the right side is just `tot - here`.
   */
  """
  xy.sort(key=lambda p: p[0])
  here = acc()
  for j, p in enumerate(xy, 1):              # j is 1-based, as in Lua
    here.add(p[1])
    if j < len(xy) and p[0] != xy[j][0] and big(j, len(xy)):
      best([val(here, tot - here), c.at, p[0]])

def cuts(tbl, rows, c, Y, acc, best):
  "Column c feeds its splits to best, skipping '?' cells."
  xy = [[r[c.at], Y(r)] for r in rows if r[c.at] != "?"]
  tot = acc()
  for p in xy: tot.add(p[1])
  (sym_cuts if isinstance(c, Sym) else num_cuts)(c, xy, tot, acc, best)

def bestcut(tbl, rows, Y, acc, best):
  "Champion cut over all x columns, as [val, at, v]."
  for c in tbl.cols.x: cuts(tbl, rows, c, Y, acc, best)
  return best()

def divide(tbl, rows, c, v):
  "Rows that hold c<=v (or c==v), and rows that do not."
  yes, no = [], []
  for r in rows: (yes if c.holds(r[c.at], v) else no).append(r)
  return yes, no

#### trees ###################################################################
"""
/**
 * A node holds its rows, its own loss, and `val`, the best loss below
 * it. Column numbers are 0-based here, so column 0 is a real column:
 * every "is this a leaf?" test must be `at is None`, never truthiness.
 */
"""

class TREE:
  "One node of a best-cut tree."
  def __init__(self, **kw):
    self.at = self.v = self.yes = self.no = None
    self.__dict__.update(kw)

  def leafed(self):
    "This node, collapsed to a single leaf."
    return TREE(mu=self.mu, loss=self.loss, val=self.loss,
                leafs=1, here=self.here)

  def walk(self, fun):
    "Call fun on every pruning of this tree."
    if self.at is None: return fun(self)
    self.yes.sides(lambda yes: self.no.sides(lambda no: fun(
      TREE(at=self.at, v=self.v, here=self.here, yes=yes, no=no,
           val=min(yes.val, no.val), leafs=yes.leafs + no.leafs))))

  def sides(self, fun):
    "This node as one leaf, then all of its prunings."
    fun(self.leafed())
    if self.at is not None: self.walk(fun)

  def leaves(self, fun):
    "Call fun on every leaf below this node."
    if self.at is None: return fun(self)
    self.yes.leaves(fun); self.no.leaves(fun)

  def gstr(self):
    "This node's goal means, as aligned columns."
    return "".join("%9s" % show(g.mid()) for g in self.here.cols.y)

  def show(self, tbl):
    """
    /**
     * One row per node. Best and worst leaves are marked UP and DOWN,
     * and siblings print lower mu first, so the better branch is above.
     */
    """
    ends = []
    self.leaves(lambda l: ends.append(l.mu))
    lo, hi = min(ends, default=inf), max(ends, default=-inf)

    def recurse(t, pre, txt):
      m = (UP   if t.at is None and t.mu == lo else
           DOWN if t.at is None and t.mu == hi else " ")
      print("%s%4d %5.2f%s  %s" % (m, len(t.here.rows), t.mu,
                                   t.gstr(), pre + txt))
      if t.at is None: return
      c = tbl.cols.all[t.at]
      sym = isinstance(c, Sym)
      pre = pre + ("" if txt == "" else "|  ")
      a = [t.yes, " == " if sym else " <= "]
      b = [t.no,  " ~= " if sym else " >  "]
      if b[0].mu < a[0].mu: a, b = b, a        # best branch first
      recurse(a[0], pre, c.name + a[1] + show(t.v))
      recurse(b[0], pre, c.name + b[1] + show(t.v))

    print(" %4s %5s" % ("n", "d2h") +
          "".join("%9s" % g.name for g in self.here.cols.y))
    recurse(self, "", "")

def Tree(tbl, rows, Y=None, acc=None):
  "Grow to the.maxd, splitting on the best cut each time."
  Y   = Y or tbl.Y()
  acc = acc or Num
  def recurse(rows, lvl):
    ys = acc()
    for r in rows: ys.add(Y(r))
    t = TREE(mu=ys.mid(), leafs=1, here=clone(tbl, rows),
             loss=ys.div() if isinstance(ys, Sym) else ys.mid())
    t.val = t.loss
    if len(rows) >= 2 * the.leaf and lvl < the.maxd:
      b = bestcut(tbl, rows, Y, acc, least())
      if b:
        c = tbl.cols.all[b[1]]
        yes, no = divide(tbl, rows, c, b[2])
        if len(yes) > 0 and len(no) > 0:
          t.at, t.v = b[1], b[2]
          t.yes, t.no = recurse(yes, lvl + 1), recurse(no, lvl + 1)
          t.val   = min(t.yes.val, t.no.val)
          t.leafs = t.yes.leafs + t.no.leafs
    return t
  return recurse(rows, 0)

#### demos ###################################################################

def test_cuts():
  "the champion cut, named"
  t = Tbl(csv())
  b = bestcut(t, t.rows, t.Y(), Num, least())
  c = t.cols.all[b[1]]
  print("best cut: %s <= %s (val %.3f)" % (c.name, b[2], b[0]))
  assert b[0] >= 0 and c

def test_show():
  "print the tree; goal means per node"
  t  = Tbl(csv())
  tr = Tree(t, t.rows)
  tr.show(t)
  assert tr.leafs > 1

def test_tree():
  "visit every pruning; keep the best"
  t  = Tbl(csv())
  tr = Tree(t, t.rows)
  n, best = 0, None
  def keep(w):
    nonlocal n, best
    n += 1
    if (best is None or w.val < best.val or
        (w.val == best.val and w.leafs < best.leafs)): best = w
  tr.walk(keep)
  print("tree: %s leafs. prunings: %s. best: %s leafs, val %s"
        % (tr.leafs, n, best.leafs, show(best.val)))
  assert best.val <= tr.val and best.leafs <= tr.leafs

def test_why():
  "one row's path to its leaf, in words"
  t    = Tbl(csv())
  tr   = Tree(t, t.rows)
  rows = sorted(t.rows, key=t.Y())
  def why(row):
    w, n = tr, 0
    while w.at is not None:
      c  = t.cols.all[w.at]
      ok = c.holds(row[w.at], w.v)
      sys.stdout.write(c.name + ((" == " if ok else " ~= ")
                                 if isinstance(c, Sym) else
                                 (" <= " if ok else " >  "))
                       + show(w.v) + "; ")
      w, n = (w.yes if ok else w.no), n + 1
    print("=> guess " + show(w.mu))
    return n
  sys.stdout.write("best  row: "); n1 = why(rows[0])
  sys.stdout.write("worst row: "); n2 = why(rows[-1])
  assert n1 <= the.maxd and n2 <= the.maxd

EGS = {"--cuts": test_cuts, "--show": test_show,
       "--tree": test_tree, "--why": test_why}

if __name__ == "__main__":
  # the Lua writes raw utf-8 bytes for the UP/DOWN marks, so do the same
  # rather than inherit whatever code page the console happens to use
  sys.stdout.reconfigure(encoding="utf-8")
  p = argparse.ArgumentParser()
  for k, v in (("--p", the.p), ("--few", the.few), ("--stop", the.stop),
               ("--leaf", the.leaf), ("--maxd", the.maxd),
               ("--seed", the.seed), ("--round", the.round)):
    p.add_argument(k, type=int, default=v)
  p.add_argument("--file", type=str, default=the.file)
  for k in EGS: p.add_argument(k, action="store_true")
  p.add_argument("--all", action="store_true")
  p.parse_args(namespace=the)
  want = [k for k in EGS if getattr(the, k[2:])] or (list(EGS) if the.all else [])
  bad = 0
  for k in want:
    srand(the.seed)                        # ezr-lib's run(): one seeded eg
    try: EGS[k]()
    except AssertionError as e: bad += 1; print(f"{k} FAILED: {e!r}")
  if the.all: print(f"failures: {bad}"); assert bad == 0
