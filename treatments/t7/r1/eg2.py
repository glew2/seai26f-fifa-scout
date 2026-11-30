#!/usr/bin/env python3
"""eg2.py: Python port of ezr-eg2.lua's --distx, --disty, --laws demos.
Num and Sym come from last week (eg1.py), with norm and dist added
here. Cols, Tbl, minkowski, distx and disty are this week's hand-port.
Everything else (csv, sorting, printing) uses Python builtins."""
import argparse, csv as csvlib
from math import exp, floor, log2
from pathlib import Path
from rand import rand, srand

TINY = 1e-32

# `the`: ezr-lib's settings table, minus the parse-the-help-string trick.
the = argparse.Namespace(p=2, round=2, seed=1234567891,
                         file=str(Path(__file__).parent / "data" / "auto93.csv"))

#### make and feed ###########################################################

def thing(s):
  "String to number, bool, or string."
  s = s.strip()
  for cast in (int, float):
    try: return cast(s)
    except ValueError: pass
  return True if s == "True" else (False if s == "False" else s)

def csv(file=None):
  "Stream rows of coerced cells off disk."
  with open(file or the.file, newline="", encoding="utf-8-sig") as f:
    for row in csvlib.reader(f):
      if row: yield [thing(s) for s in row]

#### columns #################################################################

class Num:
  "Summary of a numeric column. Trailing '-' means minimize."
  def __init__(self, name="", at=0):
    self.at, self.name = at, name
    self.n, self.mu, self.m2 = 0, 0, 0
    self.heaven = 0 if name.endswith("-") else 1   # <-- question 7

  def add(self, v, inc=1):
    if v == "?": return v
    self.n += inc
    d = v - self.mu
    self.mu += inc * d / self.n
    self.m2 += inc * d * (v - self.mu)
    return v

  def mid(self): return self.mu

  def div(self):
    return 0 if self.n < 2 else (max(self.m2, 0) / (self.n - 1)) ** 0.5

  def norm(self, v):
    "v's cdf, via a logistic; 0..1."
    if v == "?": return v
    z = (v - self.mu) / (self.div() + TINY)
    return 1 / (1 + exp(-1.702 * max(-3, min(3, z))))

  def dist(self, a, b):
    "Gap between two numbers; an unknown is pushed to the far end."
    if a == "?" and b == "?": return 1
    a, b = self.norm(a), self.norm(b)
    if a == "?": a = 0 if b > 0.5 else 1
    if b == "?": b = 0 if a > 0.5 else 1
    return abs(a - b)

class Sym:
  "Summary of a symbolic column: just the counts."
  def __init__(self, name="", at=0):
    self.at, self.name = at, name
    self.n, self.has = 0, {}

  def add(self, v, inc=1):
    if v == "?": return v
    self.n += inc
    self.has[v] = inc + self.has.get(v, 0)
    if self.has[v] <= 0: del self.has[v]
    return v

  def mid(self): return max(self.has, key=self.has.get)

  def div(self):
    return sum(-(n / self.n) * log2(n / self.n) for n in self.has.values())

  def norm(self, v): return v          # syms have no cdf

  def dist(self, a, b):
    if a == "?" and b == "?": return 1
    return 1 if a != b else 0

#### tables ##################################################################

class Cols:
  """Sort the header names into roles: a trailing "!" is the
  class, "+"/"-" a goal, "X" is ignored, the rest are the x
  (independent) columns."""
  def __init__(self, names):
    self.names, self.klass = names, None
    self.all, self.x, self.y = [], [], []
    for at, s in enumerate(names):
      col = (Sym if s[:1].islower() else Num)(s, at)
      self.all.append(col)
      if   s.endswith("!"):          self.klass = col
      elif s.endswith(("+", "-")):   self.y.append(col)
      elif s[-1:] != "X":            self.x.append(col)  # <-- q6

  def add(self, row, inc=1):
    for c in self.all: c.add(row[c.at], inc)
    return row

class Tbl:
  "Rows, plus the summaries those rows built; row 1 is the header."
  def __init__(self, src):
    src = iter(src)
    self.rows, self.cols = [], Cols(next(src))
    for row in src: self.add(row)

  def add(self, row):
    self.rows.append(self.cols.add(row))
    return row

  def distx(self, row1, row2):
    "Gap over the x columns; 0..1."
    return minkowski(self.cols.x,
                     lambda c: c.dist(row1[c.at], row2[c.at]))

  def disty(self, row):
    "Gap to heaven; 0 = best."
    return minkowski(self.cols.y,
                     lambda y: abs(y.norm(row[y.at]) - y.heaven))

  def Y(self):
    "disty as a first-class key function, for sorted()."
    return self.disty

def minkowski(cols, f):
  "p-norm mean of f(col), with p from the.p."
  d, n = 0, TINY
  for c in cols: n, d = n + 1, d + f(c) ** the.p
  return (d / n) ** (1 / the.p)

#### rendering ###############################################################

def rnd(v, n=None):
  if v % 1 == 0: return floor(v)
  n = 10 ** (the.round if n is None else n)
  v = floor(v * n + 0.5) / n
  return floor(v) if v % 1 == 0 else v

def show(x):
  "Lists print keyless; dicts as sorted ':k v' pairs."
  if isinstance(x, dict):
    return "{" + " ".join(sorted(f":{k} {show(v)}" for k, v in x.items())) + "}"
  if isinstance(x, (list, tuple)):
    return "{" + " ".join(show(v) for v in x) + "}"
  if isinstance(x, bool) or not isinstance(x, (int, float)): return str(x)
  return str(rnd(x))

#### demos ###################################################################

def test_distx():
  "gaps between rows: self, near, far"
  t = Tbl(csv())
  d = t.distx
  print(show({"self": d(t.rows[0], t.rows[0]),
              "near": d(t.rows[0], t.rows[1]),
              "far":  d(t.rows[0], t.rows[397])}))
  assert d(t.rows[0], t.rows[0]) == 0
  assert d(t.rows[0], t.rows[1]) < d(t.rows[0], t.rows[397])

def test_disty():
  "sort rows by gap to heaven; ends shown"
  t = Tbl(csv())
  d = t.Y()
  rows = sorted(t.rows, key=d)          # python's sort is stable, like keysort
  for at, r in enumerate(rows, 1):
    if at <= 3 or at > len(rows) - 3: print(f"{d(r):.3f}  {show(r)}")
    elif at == 4: print("...")
  assert d(rows[0]) <= d(rows[-1])

def test_laws():
  "100 random probes of four distance laws"
  t = Tbl(csv())
  for _ in range(100):
    a = t.rows[rand(len(t.rows)) - 1]
    b = t.rows[rand(len(t.rows)) - 1]
    assert t.distx(a, a) == 0                    # self is zero
    assert t.distx(a, b) == t.distx(b, a)        # symmetry
    v = t.distx(a, b); assert 0 <= v <= 1        # bounded x gap
    v = t.disty(a);    assert 0 <= v <= 1        # bounded y gap
  print("100 rounds, 4 laws: ok")

EGS = {"--distx": test_distx, "--disty": test_disty, "--laws": test_laws}

if __name__ == "__main__":
  p = argparse.ArgumentParser(add_help=True)
  p.add_argument("--p",    type=int,   default=the.p)
  p.add_argument("--seed", type=int,   default=the.seed)
  p.add_argument("--file", type=str,   default=the.file)
  p.add_argument("--round",type=int,   default=the.round)
  for k in EGS: p.add_argument(k, action="store_true")
  p.add_argument("--all",  action="store_true")
  the = p.parse_args()
  want = [k for k in EGS if getattr(the, k[2:])] or (list(EGS) if the.all else [])
  bad = 0
  for k in want:
    srand(the.seed)                     # ezr-lib's run(): one seeded example
    try: EGS[k]()
    except AssertionError as e: bad += 1; print(f"{k} FAILED: {e!r}")
  if the.all: print(f"failures: {bad}"); assert bad == 0
