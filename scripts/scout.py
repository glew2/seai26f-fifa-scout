"""Shared definitions for the experiment (v2: goals cost labels).

The data the generated code reads (data/scout1000.csv and the new-player
files) shows "?" for the goals OVR+ and Age-. Code buys the 1,000 players'
goals through the label oracle (lib/oracle), at most 50 per program run.
This module holds the 10 steps we build, the answer each must print, and the
scoring helpers (ezr's definition of distance to the ideal, and its `wins`).

Used by scripts/run_ladder.py (to write prompts) and scripts/check.py (to score).
"""
import csv, math, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, TRUTH = ROOT / "data", ROOT / "truth"
SCOUT = DATA / "scout1000.csv"            # what the code reads (goals hidden)
MAIN = DATA / "fifa1000.csv"              # the same players with goals (truth)
GUESS, STREAM, SUSPECT = (DATA / f for f in
                          ("guess_reports.csv", "stream_reports.csv", "suspect_reports.csv"))
TRUE_GUESS, TRUE_STREAM, TRUE_SUSPECT = (TRUTH / f for f in
                          ("guess_reports.csv", "stream_reports.csv", "suspect_reports.csv"))
PLANTED = TRUTH / "planted.json"
ORACLE = ROOT / "lib" / "oracle"
BUDGET = 50
GK_FILLER = 65.88294147   # MOOT puts this in the GK columns of every outfield player

# Ten outfield players aged 20 or under (seed 16), for ask 16.
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]

ROWS_NOTE = ('Row numbers count data rows from 0: the first row after the header '
             'is row 0.')

# The 10 steps we build: one ask per skill (all 20 asks stay in docs/requirements.md).
STEPS = [
  dict(ask=1, extra="",
       answer='{"picks": [10 row numbers of scout1000.csv, best first]}'),
  dict(ask=3,
       extra=('New players to guess: "{guess}" (same columns; their goals are hidden '
              'too, and the oracle cannot label them). Guess OVR+ for each of the '
              '200 new players.'),
       answer='{"guesses": [200 numbers, one per row of guess_reports.csv, in file order]}'),
  dict(ask=6, extra="",
       answer='{"verdict": "yes"} or {"verdict": "no"}'),
  dict(ask=7,
       extra=('The new scouting reports are in "{stream}" (200 players, same columns, '
              'goals hidden, and the oracle cannot label them). Read them one at a '
              'time, in file order. Decide on each report as it arrives, using only '
              'scout1000.csv, your labels, and the reports seen so far.'),
       answer='{"flagged": [row numbers of stream_reports.csv worth a closer look]}'),
  dict(ask=9, extra="",
       answer='{"stats": [the 3 column names most to blame, worst first]}'),
  dict(ask=12,
       extra=('The rule must be one a scout can apply by hand to a new report: '
              'at most 3 conditions, all must hold, each one free column compared to '
              'a number with <= or >=. It cannot use OVR+ or Age- (they are hidden).'),
       answer='{"rule": [["Balance", ">=", 55], ["Stamina", ">=", 60]]} (that is only an example of the format)'),
  dict(ask=14, extra="",
       answer='{"front": [row numbers of scout1000.csv on the best trade-off list]}'),
  dict(ask=16,
       extra=('"This youngster" means each of these scout1000.csv rows: '
              + ", ".join(map(str, YOUNGSTERS)) + '.'),
       answer='{"advice": {"8": "column name", "263": "column name", ...} one entry per youngster}'),
  dict(ask=17,
       extra=('Check the new scouting reports in "{suspect}" (100 players, same '
              'columns, goals hidden). Some may contain data entry errors.'),
       answer='{"suspects": [up to 10 row numbers of suspect_reports.csv, most suspicious first]}'),
  dict(ask=19, extra="",
       answer='{"verdict": "yes" or "no", "picks": [the 10 row numbers of scout1000.csv your method picks]}'),
]

def load(path):
  "Rows of a csv as dicts; numbers become floats, '?' stays a string."
  out = []
  with open(path, newline="") as f:
    for r in csv.DictReader(f):
      out.append({k: (v if v == "?" else float(v)) for k, v in r.items()})
  return out

def x_cols(rows):
  return [c for c in rows[0] if c[-1] not in "+-"]

def is_keeper(r):
  return abs(r["GK Diving"] - GK_FILLER) > 1e-6

class Ideal:
  """ezr's distance to the ideal player ('heaven': best OVR, youngest), 0 = ideal.
  Each goal is normalized as ezr's NUM.norm does: a logistic of its z-score,
  clipped at 3 standard deviations, using the mean and sd of fifa1000.csv.
  wins(r) is ezr's TBL:wins grader: 100 = the pool's best row, 0 = no better
  than the median row (clipped to -100..100)."""
  def __init__(self, rows):
    self.mu, self.sd = {}, {}
    for c in ("OVR+", "Age-"):
      v = [r[c] for r in rows]
      m = sum(v) / len(v)
      self.mu[c], self.sd[c] = m, (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5
    self.ref = sorted(self.d(r) for r in rows)
    self.lo, self.mid = self.ref[0], self.ref[len(self.ref) // 2]
  def norm(self, c, v):
    z = (v - self.mu[c]) / (self.sd[c] + 1e-32)
    return 1 / (1 + math.exp(-1.702 * max(-3, min(3, z))))
  def d(self, r):
    return (((1 - self.norm("OVR+", r["OVR+"])) ** 2 + self.norm("Age-", r["Age-"]) ** 2) / 2) ** 0.5
  def wins(self, r):
    return max(-100, min(100, 100 * (1 - (self.d(r) - self.lo) / (self.mid - self.lo + 1e-32))))
  def pctile(self, r):
    "% of fifa1000 players further from ideal than r."
    d = self.d(r)
    return 100 * sum(1 for x in self.ref if x > d) / len(self.ref)
  def top10pct_cut(self):
    return self.ref[len(self.ref) // 10]

# ---- the `same` test, ported from ezr.lua (cohen + cliffs + ks) ----
def cohen(xs, ys):
  n, m = len(xs), len(ys)
  mx, my = sum(xs) / n, sum(ys) / m
  vx = sum((x - mx) ** 2 for x in xs) / (n - 1)
  vy = sum((y - my) ** 2 for y in ys) / (m - 1)
  sd = (((n - 1) * vx + (m - 1) * vy) / (n + m - 2)) ** 0.5
  return abs(mx - my) / (sd + 1e-32)

def cliffs(xs, ys):
  xs, ys = sorted(xs), sorted(ys)
  gt = lt = j = k = 0
  for x in xs:
    while j < len(ys) and ys[j] < x: j += 1; k = j
    while k < len(ys) and ys[k] == x: k += 1
    gt += j; lt += len(ys) - k
  return abs(gt - lt) / (len(xs) * len(ys))

def ks(xs, ys):
  xs, ys = sorted(xs), sorted(ys)
  nx, ny, d, p, q = len(xs), len(ys), 0, 0, 0
  while p < nx and q < ny:
    v = min(xs[p], ys[q])
    while p < nx and xs[p] == v: p += 1
    while q < ny and ys[q] == v: q += 1
    d = max(d, abs(p / nx - q / ny))
  return d / ((nx + ny) / (nx * ny)) ** 0.5

def same(xs, ys):
  return cohen(xs, ys) <= .35 and cliffs(xs, ys) <= .195 and ks(xs, ys) <= 1.36
