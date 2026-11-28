"""Step 9: spot scouting reports whose stats look like a data entry error.

Approach (standard library only, no labels needed):
  The goals (OVR+, Age-) are hidden in suspect_reports.csv, and a typo shows
  up in the free stats themselves. Those stats are strongly tied together.
  For example, PAC follows Acceleration and Sprint Speed, and DEF follows
  the tackling stats. So we do not spend any of the label budget.

  1. Read scout1000 as the reference population. Split it into goalkeepers
     and outfielders with the same rule as the earlier steps. Their stat
     patterns differ: outfielders carry filler GK numbers.
  2. For each group and each free column, fit a ridge regression that
     predicts the column from all the other free columns. Everything is
     standardised and solved from one correlation matrix, so it is fast.
  3. Score every cell of every new report:
         z = (actual - predicted) / robust residual scale
     The robust scale is the MAD of the reference residuals.
     A single mistyped number gives one cell a huge |z|.
  4. Hard rule checks score even higher. These are:
       - a stat outside 0..99;
       - Weak foot or Skill moves not a whole number from 1 to 5;
       - a missing value.
  5. Row score = the largest cell score. The threshold comes from the
     reference rows (99.5th percentile, at least 6). Reports above it are
     suspects, most suspicious first, up to 10.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
GOALS = ("OVR+", "Age-")
MAX_OUT = 10
MIN_THRESH = 6.0
HARD_BASE = 50.0


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        rec = {}
        for h, v in zip(header, r):
            try:
                x = float(v)
                rec[h] = x if math.isfinite(x) else None
            except ValueError:
                rec[h] = None
        data.append(rec)
    return header, data


header, players = load(DATA)
_, reports = load(SUSPECT)
free_cols = [h for h in header if h not in GOALS]
D = len(free_cols)

col_mean = {}
for c in free_cols:
    vals = [p.get(c) for p in players if p.get(c) is not None]
    col_mean[c] = sum(vals) / len(vals) if vals else 50.0

missing = []
for p in reports:
    miss = [c for c in free_cols if p.get(c) is None]
    missing.append(miss)
for p in players + reports:
    for c in free_cols:
        if p.get(c) is None:
            p[c] = col_mean[c]

POS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10,
           "Shot Power": 10, "Reactions": 8, "Dribbling": 7,
           "Ball Control": 10, "Volleys": 2, "Long Shots": 3,
           "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14,
          "Acceleration": 7, "Sprint Speed": 6, "Agility": 3,
          "Reactions": 7, "Short Passing": 9, "Vision": 6,
          "Finishing": 10, "Positioning": 9, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15,
            "Dribbling": 13, "Agility": 3, "Reactions": 7,
            "Positioning": 9, "Shot Power": 5, "Long Shots": 5,
            "Finishing": 7, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13,
           "Ball Control": 14, "Dribbling": 7, "Reactions": 8,
           "Interceptions": 5, "Positioning": 6, "Standing Tackle": 5,
           "Stamina": 6, "Long Shots": 4},
    "CDM": {"Short Passing": 14, "Long Passing": 10, "Interceptions": 14,
            "Def Awareness": 14, "Standing Tackle": 12, "Sliding Tackle": 5,
            "Reactions": 7, "Ball Control": 10, "Stamina": 6,
            "Strength": 4, "Aggression": 5},
    "FB": {"Sliding Tackle": 14, "Standing Tackle": 11, "Interceptions": 12,
           "Def Awareness": 8, "Crossing": 9, "Stamina": 8, "Reactions": 8,
           "Ball Control": 7, "Short Passing": 7, "Sprint Speed": 7,
           "Heading Accuracy": 4},
    "CB": {"Def Awareness": 17, "Standing Tackle": 17, "Sliding Tackle": 13,
           "Heading Accuracy": 10, "Strength": 10, "Interceptions": 13,
           "Aggression": 7, "Reactions": 5, "Jumping": 3, "Short Passing": 5},
}
GKW = {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5,
       "GK Positioning": 21, "GK Reflexes": 21, "Reactions": 11}
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STAR_COLS = ("Weak foot", "Skill moves")


def wavg(p, w):
    return sum(p[k] * v for k, v in w.items()) / sum(w.values())


def is_gk(p):
    out_best = max(wavg(p, w) for w in POS.values())
    gk_rating = wavg(p, GKW)
    integer_gk = all(abs(p[c] - round(p[c])) < 1e-9 for c in GK)
    return integer_gk and gk_rating > out_best


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
            for i in range(n)]


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class GroupModel:
    """Predict each free column from the others (standardised ridge)."""

    def __init__(self, rows, lam):
        n = len(rows)
        self.mu = [sum(r[j] for r in rows) / n for j in range(D)]
        self.sd = [math.sqrt(sum((r[j] - self.mu[j]) ** 2 for r in rows) / n)
                   or 1.0 for j in range(D)]
        Z = [self.std(r) for r in rows]
        G = [[0.0] * D for _ in range(D)]
        for z in Z:
            for a in range(D):
                za = z[a]
                if za == 0.0:
                    continue
                Ga = G[a]
                for c in range(a, D):
                    Ga[c] += za * z[c]
        for a in range(D):
            for c in range(a, D):
                G[a][c] /= n
                G[c][a] = G[a][c]
        self.coef = []
        for j in range(D):
            others = [k for k in range(D) if k != j]
            A = [[G[a][c] + (lam if a == c else 0.0) for c in others]
                 for a in others]
            b = [G[a][j] for a in others]
            self.coef.append((others, solve(A, b)))
        # robust residual scale per column, from the reference rows
        res = [[self.resid(z, j) for z in Z] for j in range(D)]
        self.scale = []
        for j in range(D):
            r = res[j]
            mad = 1.4826 * median([abs(x - median(r)) for x in r])
            rms = math.sqrt(sum(x * x for x in r) / len(r))
            self.scale.append(max(mad, 0.25 * rms, 0.05))
        self.ref_z = [[res[j][i] / self.scale[j] for j in range(D)]
                      for i in range(n)]

    def std(self, r):
        return [(r[j] - self.mu[j]) / self.sd[j] for j in range(D)]

    def resid(self, z, j):
        others, b = self.coef[j]
        return z[j] - sum(bk * z[k] for bk, k in zip(b, others))

    def cell_scores(self, raw):
        z = self.std(raw)
        out = []
        for j in range(D):
            r = self.resid(z, j)
            expected = raw[j] - r * self.sd[j]
            out.append((r / self.scale[j], expected))
        return out


raw_p = [[p[c] for c in free_cols] for p in players]
raw_r = [[p[c] for c in free_cols] for p in reports]
gk_p = [is_gk(p) for p in players]
gk_r = [is_gk(p) for p in reports]

of_rows = [r for r, g in zip(raw_p, gk_p) if not g]
gk_rows = [r for r, g in zip(raw_p, gk_p) if g]
models = {False: GroupModel(of_rows, 0.05)}
models[True] = GroupModel(gk_rows, 0.3) if len(gk_rows) >= 15 else models[False]
print(f"Reference: {len(of_rows)} outfielders, {len(gk_rows)} goalkeepers "
      f"from scout1000 (no labels bought)")

ref_scores = []
for g in (False, True):
    m = models[g]
    if g and m is models[False]:
        continue
    ref_scores += [max(abs(v) for v in zs) for zs in m.ref_z]
ref_scores.sort()
q = ref_scores[min(len(ref_scores) - 1, int(0.995 * len(ref_scores)))]
THRESH = max(MIN_THRESH, q)
print(f"Reference row score 99.5th percentile = {q:.2f}; "
      f"threshold = {THRESH:.2f}")


def hard_checks(p, miss):
    found = []
    for c in miss:
        found.append((HARD_BASE, c, "missing", None))
    for c in free_cols:
        v = p[c]
        if c in miss:
            continue
        if c in STAR_COLS:
            if v < 1 or v > 5 or abs(v - round(v)) > 1e-9:
                found.append((HARD_BASE + 10 + abs(v - 3), c, v, "1-5 whole"))
        elif v < 0 or v > 99:
            dist = (0 - v) if v < 0 else (v - 99)
            found.append((HARD_BASE + 10 + dist, c, v, "0-99"))
    return found


results = []
for r_no, (p, raw) in enumerate(zip(reports, raw_r)):
    model = models[gk_r[r_no]]
    cells = model.cell_scores(raw)
    j_best = max(range(D), key=lambda j: abs(cells[j][0]))
    z_best, exp_best = cells[j_best]
    soft = abs(z_best)
    hard = hard_checks(p, missing[r_no])
    hard_best = max(hard, key=lambda h: h[0]) if hard else None
    if hard_best and hard_best[0] > soft:
        score = hard_best[0]
        col = hard_best[1]
        why = (f"missing value" if hard_best[2] == "missing"
               else f"value {hard_best[2]:g} outside {hard_best[3]}")
    else:
        score = soft
        col = free_cols[j_best]
        why = (f"value {raw[j_best]:g}, expected about {exp_best:.0f} "
               f"(z={z_best:+.1f})")
    results.append((score, r_no, col, why, gk_r[r_no]))

results.sort(key=lambda t: -t[0])

print(f"\nMost unusual reports (score = largest cell |z| or rule breach):")
print(f"{'row':>4} {'score':>7} {'type':>8}  {'column':<18} reason")
for score, r_no, col, why, g in results[:15]:
    flag = " <- suspect" if score >= THRESH else ""
    print(f"{r_no:>4} {score:>7.1f} {'GK' if g else 'outfield':>8}  "
          f"{col:<18} {why}{flag}")

suspects = [r_no for score, r_no, _, _, _ in results if score >= THRESH][:MAX_OUT]
if not suspects and results:
    suspects = [results[0][1]]
    print("\nNo report clears the threshold; listing the single most unusual one.")

print(f"\nSuspected data entry errors: {len(suspects)} report(s). "
      "Each has a stat that is far off what the player's other stats imply, "
      "or that breaks a basic rule. Check these entries against the source.")
print(json.dumps({"suspects": suspects}))
