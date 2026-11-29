"""step9.py - Spot scouting reports whose stats look like a data entry error.

The scout's question: which of the 100 new reports in suspect_reports.csv look
like someone typed a stat in wrong?

No labels are needed for this. Every check uses only the free stats, so the
oracle is never called and the label budget is not touched.

How it works:
  1. Hard checks. A report is flagged if a value is
       - missing or not a number,
       - outside 1..99 (Weak foot and Skill moves: outside 1..5),
       - not a whole number in a column that is always whole in the pool,
       - far outside the range seen in the 1,000 pool players.
  2. Consistency checks. The stats of a real player hang together: the face
     stats (PAC, SHO, ...) summarise the detailed stats, and related stats
     move together. For every column we fit a ridge regression on the pool
     that predicts it from all the other columns. Goalkeepers and outfield
     players get separate models, because their face stats mean different
     things. Each report gets a robust z-score per column:
         z = (value - prediction) / robust spread of pool residuals
     A typo (for example 85 typed as 58, or 7 typed as 77) leaves one value
     that its own row cannot explain, so it gets a large |z|.
  3. Suspicion score = largest |z| in the row, plus a large bonus for every
     hard-check failure. The cut-off is set from the pool's own scores
     (99th percentile, at least 5), so normal players are rarely flagged.
  4. Up to 10 reports above the cut-off are listed, most suspicious first,
     with the stat that looks wrong and the value we expected.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
GOALS = ("OVR+", "Age-")
SMALL = ("Weak foot", "Skill moves")
LAM = 2.0
MAX_OUT = 10
HARD = 100.0
MIN_CUT = 5.0
GK_COLS = ("GK Diving", "GK Handling", "GK Positioning", "GK Reflexes")
OUT_COLS = ("Finishing", "Short Passing", "Dribbling", "Ball Control", "Standing Tackle")


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def read(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def matrix(header, rows, names):
    idx = {h: k for k, h in enumerate(header)}
    out = []
    for r in rows:
        v = []
        for nm in names:
            k = idx.get(nm)
            v.append(to_float(r[k]) if k is not None and k < len(r) else None)
        out.append(v)
    return out


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c] / piv
                Mr, Mc = M[r], M[c]
                for k in range(c, n + 1):
                    Mr[k] -= f * Mc[k]
    return [M[i][n] / (M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12) for i in range(n)]


def is_gk(idx, x):
    g = [x[idx[c]] for c in GK_COLS if c in idx and x[idx[c]] is not None]
    o = [x[idx[c]] for c in OUT_COLS if c in idx and x[idx[c]] is not None]
    if not g or not o:
        return False
    return median(g) > median(o) + 15


class GroupModel:
    """Predicts every column from all the others (ridge, standardised)."""

    def __init__(self, rows, m):
        n = len(rows)
        self.m = m
        self.mu = [sum(r[j] for r in rows) / n for j in range(m)]
        self.sd = [math.sqrt(sum((r[j] - self.mu[j]) ** 2 for r in rows) / n) or 1.0
                   for j in range(m)]
        Z = [self.z(r) for r in rows]
        G = [[sum(z[a] * z[b] for z in Z) for b in range(m)] for a in range(m)]
        self.w = []
        for j in range(m):
            others = [k for k in range(m) if k != j]
            A = [[G[a][b] + (LAM if a == b else 0.0) for b in others] for a in others]
            bb = [G[a][j] for a in others]
            self.w.append((others, solve(A, bb)))
        # Robust spread of pool residuals per column (raw units).
        self.rs = []
        self.pool_resid = []
        for j in range(m):
            res = [self.residual(z, j) for z in Z]
            self.pool_resid.append(res)
            med = median(res)
            mad = median([abs(r - med) for r in res]) * 1.4826
            self.rs.append(max(mad, 0.75))
        self.pool_Z = Z

    def z(self, x):
        return [(v - a) / s for v, a, s in zip(x, self.mu, self.sd)]

    def predict(self, z, j):
        others, w = self.w[j]
        return self.mu[j] + self.sd[j] * sum(wk * z[k] for wk, k in zip(w, others))

    def residual(self, z, j):
        return (z[j] * self.sd[j] + self.mu[j]) - self.predict(z, j)

    def zscores(self, x):
        z = self.z(x)
        out = []
        for j in range(self.m):
            pred = self.predict(z, j)
            out.append(((x[j] - pred) / self.rs[j], pred))
        return out


def main():
    header, rows = read(DATA)
    names = [h for h in header if h not in GOALS]
    m = len(names)
    idx = {nm: k for k, nm in enumerate(names)}
    P = matrix(header, rows, names)
    n = len(P)

    # Pool column facts: fill, range, whole-number columns.
    means, lo, hi, whole = [], [], [], []
    for j in range(m):
        vals = [x[j] for x in P if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
        lo.append(min(vals) if vals else 0.0)
        hi.append(max(vals) if vals else 99.0)
        whole.append(bool(vals) and all(abs(v - round(v)) < 1e-9 for v in vals))
    for x in P:
        for j in range(m):
            if x[j] is None:
                x[j] = means[j]

    # Group models: goalkeepers and outfield players.
    gk_flag = [is_gk(idx, x) for x in P]
    groups = {"GK": [x for x, g in zip(P, gk_flag) if g],
              "OUT": [x for x, g in zip(P, gk_flag) if not g]}
    models = {}
    for g, gr in groups.items():
        models[g] = GroupModel(gr if len(gr) >= 30 else P, m)
    print(f"Pool: {n} players ({len(groups['GK'])} goalkeepers, "
          f"{len(groups['OUT'])} outfield); one consistency model per group")

    # Cut-off from pool scores.
    pool_scores = []
    for g, mdl in models.items():
        for k in range(len(mdl.pool_Z)):
            pool_scores.append(max(abs(mdl.pool_resid[j][k]) / mdl.rs[j] for j in range(m)))
    pool_scores.sort()
    cut = max(MIN_CUT, pool_scores[min(len(pool_scores) - 1, int(0.99 * len(pool_scores)))])
    print(f"Cut-off: suspicion score >= {cut:.2f} (pool 99th percentile, at least {MIN_CUT})")

    # Score suspect reports.
    sh, srows = read(SUSPECT)
    S = matrix(sh, srows, names)
    results = []
    for r, x in enumerate(S):
        issues = []
        hard = 0
        xf = list(x)
        for j, nm in enumerate(names):
            v = x[j]
            if v is None:
                issues.append((HARD, f"{nm} is missing or not a number"))
                hard += 1
                xf[j] = means[j]
                continue
            top = 5 if nm in SMALL else 99
            if v < 1 or v > top:
                issues.append((HARD, f"{nm} = {v:g} is outside 1..{top}"))
                hard += 1
            elif whole[j] and abs(v - round(v)) > 1e-9:
                issues.append((HARD * 0.5, f"{nm} = {v:g} is not a whole number"))
                hard += 1
            else:
                span = hi[j] - lo[j]
                if v < lo[j] - 0.25 * span or v > hi[j] + 0.25 * span:
                    issues.append((HARD * 0.3, f"{nm} = {v:g} far outside pool range "
                                               f"{lo[j]:g}..{hi[j]:g}"))
                    hard += 1
        g = "GK" if is_gk(idx, xf) else "OUT"
        zs = models[g].zscores(xf)
        jmax = max(range(m), key=lambda j: abs(zs[j][0]))
        zmax, pred = zs[jmax]
        score = abs(zmax) + sum(s for s, _ in issues)
        why = [t for _, t in sorted(issues, key=lambda t: -t[0])]
        why.append(f"{names[jmax]} = {xf[jmax]:g} but its other stats suggest "
                   f"~{pred:.0f} (z {zmax:+.1f})")
        results.append((score, r, g, why))

    results.sort(key=lambda t: -t[0])
    suspects = [r for s, r, g, w in results if s >= cut][:MAX_OUT]

    print(f"\nChecked {len(S)} reports; {sum(1 for t in results if t[0] >= cut)} "
          f"score above the cut-off.")
    print(f"{'rank':>4} {'row':>4} {'type':>4} {'score':>7}  reason")
    for k, (s, r, g, why) in enumerate(results[:max(MAX_OUT, len(suspects))], 1):
        mark = "" if r in suspects else "  (below cut-off)"
        print(f"{k:>4} {r:>4} {g:>4} {s:>7.1f}  {why[0]}{mark}")
        for extra in why[1:3]:
            print(f"{'':>23}{extra}")
    print("\nA high score means the row contains a value its other stats cannot explain. "
          "Check these reports with the source before using them.")
    print("Labels used: 0 (only free stats were needed)")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
