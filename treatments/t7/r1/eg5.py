#!/usr/bin/env python3
"""
/**
 * eg5.py: Python port of ezr-eg5.lua's --label, --acquire, --holdout
 * and --holdouts demos. Tbl and disty come from week 2 (eg2.py),
 * poles and shuffle from week 3 (eg3.py), Tree from week 4 (eg4.py).
 *
 * New this week: label, the labelling seam inside disty, acquire,
 * acquirer and holdout, plus TREE.leaf, which week 4 traced as
 * unreachable and this week's holdout finally calls.
 *
 * Everything else (shuffling, slicing, sorting) uses Python builtins.
 */
"""
import argparse
from math import floor

import eg2, eg3, eg4
from eg2 import Num, Tbl, csv, show
from eg3 import shuffle
from eg4 import TREE, Tree
from rand import rand, srand

the = eg2.the            # the one settings object every module reads
the.budget = 50          # acquire: max labels
the.check  = 5           # holdout: test rows labelled
the.keepf  = 0.66        # acquire: pool kept per cull
the.more   = 4           # acquire: labels per round

#### the labelling seam ######################################################
"""
/**
 * Until now every y value arrived free in the csv. Drop that. A row is
 * born with "?" goals and an oracle, t.model, that can compute them one
 * row at a time. Asking disty is what buys them, and the answer folds
 * into the column summaries, so the ruler sharpens as spending grows.
 *
 * Nothing else in the system changes. Every caller that already asked
 * for disty now pays for a label without knowing it, which is exactly
 * where the money leaks out and exactly where it must be counted.
 */
"""

def label(i, row):
  "Ask i.model for this row's goals, then fold them in."
  f = i.model([row[c.at] for c in i.cols.x], len(i.cols.y))
  for j, y in enumerate(i.cols.y):
    row[y.at] = y.add(f[j])
  return row

# keep the pre-patch disty on the class, so a re-import rewraps the
# original rather than wrapping the wrapper and recursing forever
_disty_was = getattr(Tbl, "_disty_unpatched", Tbl.disty)

def _disty(i, row):
  "Gap to heaven; rows born '?' get labelled on demand, right here."
  born_blank = row[i.cols.y[0].at] == "?"
  if born_blank and getattr(i, "model", None) is not None:
    label(i, row)
  return _disty_was(i, row)

Tbl._disty_unpatched, Tbl.disty = _disty_was, _disty

def clone(tbl, rows=()):
  "Week 3's clone, but a clone of a live model stays live."
  u = eg3.clone(tbl, rows)
  u.model = getattr(tbl, "model", None)
  return u

def _tree_leaf(t, tbl, row):
  "Walk a row to its leaf; the leaf's mean is the guess."
  while t.at is not None:
    c = tbl.cols.all[t.at]
    t = t.yes if c.holds(row[t.at], t.v) else t.no
  return t.mu

TREE.leaf = _tree_leaf

#### acquire #################################################################
"""
/**
 * Label a few rows, cull the pool toward the good pole, loop.
 *
 * Week 3 labelled two poles and kept half. This hedges that bet: keep
 * the.keepf (0.66) of the pool per cull instead of half, and spend
 * the.more (4) labels per round instead of two. A gentler cull,
 * steadied by more evidence.
 *
 * `lab` is a plain list of labelled rows. acquire rebuilds its own
 * `seen` set on entry, keyed by row identity, because the same row
 * object can reappear in a later reshuffled pool and must not be
 * bought twice.
 */
"""

def acquire(tbl, rows, cap, lab, lo=None, hi=None):
  """
  /**
   * One sweep: spend up to the.more labels per round, then keep the
   * the.keepf fraction of the pool nearest the good pole. Stops when
   * the budget is gone or the pool is too small to split.
   */
  """
  seen = {id(r) for r in lab}
  while len(rows) >= 2 * the.leaf:
    more, new = min(the.more, cap - len(lab)), []    # see question 6
    for r in rows:                      # new = labels in this pool
      if id(r) in seen:
        new.append(r)
      elif more > 0:
        more -= 1; seen.add(id(r))
        lab.append(r); new.append(r)
    if len(lab) >= cap: return lab                   # budget spent
    keep = max(1, floor(the.keepf * len(rows)))
    rows = sorted(rows, key=eg3.poles(tbl, new, lo, hi)[0])[:keep]
  return lab

def acquirer(tbl, cap):
  """
  /**
   * Sweep until the budget is spent or no sweep makes progress. A
   * log-n chop reaches a tiny pool long before the budget runs dry, so
   * each restart reshuffles and descends again, anchored at the best
   * and worst rows labelled so far. Every restart inherits everything
   * paid for to date.
   */
  """
  lab, lo, hi = [], None, None
  while True:
    b4  = len(lab)
    lab = acquire(tbl, shuffle(tbl.rows), cap, lab, lo, hi)
    if len(lab) >= cap or len(lab) >= len(tbl.rows) or len(lab) == b4:
      break                                 # full, or no progress
    t = sorted(lab, key=tbl.Y())
    lo, hi = t[0], t[-1]                    # best + worst seen
  return sorted(lab, key=tbl.Y())

def holdout(tbl, how=None):
  """
  /**
   * The honest score. Split in half, spend the budget on the train
   * half only, grow a tree from those labels, rank the UNSEEN test
   * half with it, then pay the last the.check labels to confirm the
   * top of that ranking. Everything is counted; nothing is peeked at.
   */
  """
  how   = how or acquirer
  rows  = shuffle(tbl.rows)
  n     = floor(len(rows) / 2)
  train, test = rows[:n], rows[n:]
  lab   = how(clone(tbl, train), the.budget - the.check)
  assert len(lab) + the.check <= the.budget      # spend, counted
  t     = Tree(tbl, lab)
  top   = sorted(test, key=lambda r: t.leaf(tbl, r))[:the.check]
  return sorted(top, key=tbl.Y())[0]

#### demos ###################################################################

def Pool():
  """
  /**
   * A pool whose goals do not exist yet: 200 rows of three random x
   * cells and two "?" goals, plus the oracle that can compute them.
   */
  """
  u = [["X1", "X2", "X3", "F1-", "F2-"]]
  for _ in range(200):
    u.append([rand(), rand(), rand(), "?", "?"])
  u = Tbl(u)
  def model(xs, ny=None):               # two goals, both minimized
    a = (xs[0] - 0.2) ** 2 + (xs[1] - 0.8) ** 2
    b = (xs[0] - 0.9) ** 2 + (xs[2] - 0.5) ** 2
    return [a, b]
  u.model = model
  return u

def test_label():
  "goals bought on demand, one row at a time"
  t  = Pool()
  y1 = t.cols.y[0]
  r  = t.rows[0]
  assert r[y1.at] == "?"               # born blank
  assert y1.n == 0                     # nothing known yet
  t.disty(r)                           # the seam fires
  assert r[y1.at] != "?"               # now labelled
  assert y1.n == 1                     # and folded in
  t.disty(r)                           # ask again: no new label
  print("row 1 goals %s; labels bought so far %s" % (show(r[3:]), y1.n))
  assert y1.n == 1                     # still one

def test_acquire():
  "spend the budget; how good was the best buy"
  t   = Tbl(csv())
  lab = acquirer(t, the.budget - the.check)
  all_ = sorted(map(t.Y(), t.rows))
  best, mid = t.disty(lab[0]), all_[floor(len(all_) / 2)]
  print("%s labels of %s rows: best %.3f, median row %.3f, pool best %.3f"
        % (len(lab), len(t.rows), best, mid, all_[0]))
  assert len(lab) <= the.budget - the.check          # budget respected
  assert best < mid                                  # and it paid off
  assert t.disty(lab[0]) <= t.disty(lab[-1])         # sorted

def test_holdout():
  "train half buys labels; test half is judged"
  t    = Tbl(csv())
  best = holdout(t)
  all_ = sorted(map(t.Y(), t.rows))
  mid  = all_[floor(len(all_) / 2)]
  print("holdout winner %.3f, median row %.3f, pool best %.3f"
        % (t.disty(best), mid, all_[0]))
  assert t.disty(best) < mid

def test_holdouts():
  "20 holdouts: report the spread, not one run"
  t    = Tbl(csv())
  all_ = sorted(map(t.Y(), t.rows))
  mid  = all_[floor(len(all_) / 2)]
  ds   = sorted(t.disty(holdout(t)) for _ in range(20))
  n    = sum(1 for d in ds if d < mid)
  print("20 holdouts: lo %.3f, mid %.3f, hi %.3f; beat the median row %s/20"
        % (ds[0], ds[floor(len(ds) / 2)], ds[-1], n))
  assert ds[floor(len(ds) / 2)] < mid      # typical run is useful
  assert n >= 18                           # and it rarely misfires

EGS = {"--acquire": test_acquire, "--holdout": test_holdout,
       "--holdouts": test_holdouts, "--label": test_label}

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
    srand(the.seed)                    # ezr-lib's run(): one seeded eg
    try: EGS[k]()
    except AssertionError as e: bad += 1; print(f"{k} FAILED: {e!r}")
  if the.all: print(f"failures: {bad}"); assert bad == 0
