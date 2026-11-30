#!/usr/bin/env python3
"""eg3.py: Python port of ezr-eg3.lua's --half and --node demos.
Tbl, distx and disty come from last week (eg2.py). New this week are
poles, halve, Node and leaf, plus the shuffle and sample they lean on.
Everything else (sorting, slicing, printing) uses Python builtins."""
import argparse
from math import floor
import eg2
from eg2 import TINY, Tbl, csv, show
from rand import rand, srand

# ezr.lua adds two settings this week; `the` is eg2's object, so both
# modules keep reading the same one.
the = eg2.the
the.few  = 128    # sample size for cheap guesses
the.stop = 32     # min rows before a split halts

#### sampling ################################################################

def shuffle(lst):
  "Fisher-Yates; copies first, so the input survives."
  t = list(lst)
  for at in range(len(t), 1, -1):
    j = rand(at)
    t[at - 1], t[j - 1] = t[j - 1], t[at - 1]
  return t

def some(lst, k):
  "k items at random, or all of them if k is too big."
  return shuffle(lst)[:k]

#### clusters ################################################################

def clone(tbl, rows=()):
  "Same header, fresh summaries."
  u = Tbl([tbl.cols.names])
  for r in rows: u.add(r)
  return u

def poles(tbl, rows, lo=None, hi=None):
  """Find two far poles and return the projector that ranks any row
  between them, best pole first."""
  def far(r):
    return sorted(rows, key=lambda z: tbl.distx(z, r))[-1]
  if lo is None: lo = far(rows[rand(len(rows)) - 1])
  if hi is None: hi = far(lo)
  if tbl.disty(lo) > tbl.disty(hi): lo, hi = hi, lo
  c = tbl.distx(lo, hi) + TINY
  def project(r):                              # the cosine rule; see q9
    return (tbl.distx(lo, r) ** 2 + c * c
            - tbl.distx(hi, r) ** 2) / (2 * c)
  return project, lo, hi

def halve(tbl, rows=None):
  "Split on the far poles, best half first."
  rows = tbl.rows if rows is None else rows
  fun, a, b = poles(tbl, some(rows, the.few))
  rows = sorted(rows, key=fun)
  n = floor(len(rows) / 2)
  return a, b, rows[:n], rows[n:]

class Node:
  "Tree of halves; stop once a node is too small to bother splitting."
  def __init__(self, tbl, rows=None):
    rows = tbl.rows if rows is None else rows
    self.here = clone(tbl, rows)
    self.a = self.b = self.lo = self.hi = None
    if len(rows) >= 2 * the.stop:
      a, b, lo, hi = halve(tbl, rows)       # note: the root tbl
      self.a, self.b = a, b
      if len(lo) > 0 and len(hi) > 0:
        self.lo, self.hi = Node(tbl, lo), Node(tbl, hi)

  def leaf(self, row):
    "Walk a row to its leaf, via the nearer pole at each level."
    i = self
    while i.lo:
      t = i.here                            # this node's summaries
      i = i.lo if t.distx(row, i.a) <= t.distx(row, i.b) else i.hi
    return i

#### demos ###################################################################

def test_half():
  "split on far poles; better pole first"
  t = Tbl(csv())
  a, b, lo, hi = halve(t, t.rows)
  print(show({"lo": len(lo), "hi": len(hi),
              "a": t.disty(a), "b": t.disty(b)}))
  assert len(lo) + len(hi) == len(t.rows)      # rows conserved
  assert t.disty(a) <= t.disty(b)              # best pole first

def test_node():
  "tree of halves; rows conserved in leafs"
  t = Tbl(csv())
  nd = Node(t)
  n = leafs = 0
  def walk(x):
    nonlocal n, leafs
    if x.lo: walk(x.lo); walk(x.hi)
    else:    n, leafs = n + len(x.here.rows), leafs + 1
  walk(nd)
  print(show({"leafs": leafs, "rows": n,
              "leaf1": t.disty(nd.leaf(t.rows[0]).here.rows[0])}))
  assert n == len(t.rows) and leafs > 1

EGS = {"--half": test_half, "--node": test_node}

if __name__ == "__main__":
  p = argparse.ArgumentParser()
  for k, v in (("--p", the.p), ("--few", the.few), ("--stop", the.stop),
               ("--seed", the.seed), ("--round", the.round)):
    p.add_argument(k, type=int, default=v)
  p.add_argument("--file", type=str, default=the.file)
  for k in EGS: p.add_argument(k, action="store_true")
  p.add_argument("--all", action="store_true")
  p.parse_args(namespace=the)
  want = [k for k in EGS if getattr(the, k[2:])] or (list(EGS) if the.all else [])
  bad = 0
  for k in want:
    srand(the.seed)                            # ezr-lib's run(): one seeded eg
    try: EGS[k]()
    except AssertionError as e: bad += 1; print(f"{k} FAILED: {e!r}")
  if the.all: print(f"failures: {bad}"); assert bad == 0
