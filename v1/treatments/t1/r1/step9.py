"""Step 9: spot scouting reports whose stats look like a data entry error.

Method (standard library only):
  * Hard checks catch values that cannot be right:
      - missing or non-numeric values,
      - ratings outside 1..99, Weak foot / Skill moves outside 1..5,
      - an age outside 15..45,
      - fractional values in columns that are always whole numbers.
        The exception is the filled-in GK stats of outfield players.
  * Soft checks catch values that are possible on their own but do not fit
    the rest of the player's stats. FIFA stats are strongly linked. For
    example, PAC follows Acceleration and Sprint Speed, and a goalkeeper's
    face stats equal his GK stats.
      - For every column, a ridge regression predicts that column from all
        the other columns. It is learned on fifa1000.csv, with separate
        models for goalkeepers and outfield players. Goalkeepers are
        detected as in the earlier steps.
      - Surprise = |actual - predicted| / typical prediction error, where
        the typical error is measured on fifa1000.csv. A typo such as 7
        instead of 77 gives a very large surprise in that one column.
  * Row score = the largest hard-check score or surprise in the row.
  * A row is a suspect when its score is above what is seen in clean data.
    The threshold is the 99.5th percentile of row scores on fifa1000.csv,
    and it is never below 4.
  * Up to 10 suspects are reported, most suspicious first.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STAR_SCALE = ["Weak foot", "Skill moves"]
AGE = "Age-"
LAMBDA = 1.0
MIN_THRESHOLD = 4.0
TOP_N = 10
HARD = 100.0


def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_raw(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            rows.append([c.strip() for c in r])
    return header, rows


def is_gk(vals, idx):
    d = vals[idx["GK Diving"]]
    p = vals[idx["PAC"]]
    if d is None or p is None:
        return False
    return abs(d - round(d)) < 1e-6 and abs(p - d) < 1e-6


def mean(v):
    return sum(v) / len(v) if v else 0.0


def std(v):
    if len(v) < 2:
        return 1.0
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) or 1.0


def gram(Z):
    p = len(Z[0])
    G = [[0.0] * p for _ in range(p)]
    for z in Z:
        for a in range(p):
            za = z[a]
            if za == 0.0:
                continue
            Ga = G[a]
            for c in range(a, p):
                Ga[c] += za * z[c]
    for a in range(p):
        for c in range(a):
            G[a][c] = G[c][a]
    return G


def solve(G, b, lam):
    p = len(b)
    A = [G[i][:] + [b[i]] for i in range(p)]
    for i in range(1, p):  # no penalty on the intercept
        A[i][i] += lam
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            continue
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        rowc = A[col]
        for r in range(p):
            if r != col:
                f = A[r][col] / pv
                if f != 0.0:
                    rr = A[r]
                    for c in range(col, p + 1):
                        rr[c] -= f * rowc[c]
    return [A[i][p] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(p)]


class GroupModel:
    """Predict each column from all the other columns (ridge regression)."""

    def __init__(self, X):
        self.p = len(X[0])
        p = self.p
        self.mu = [mean([x[k] for x in X]) for k in range(p)]
        self.sd = [std([x[k] for x in X]) for k in range(p)]
        Z = [[1.0] + self.std_row(x) for x in X]
        G = gram(Z)
        self.w = []
        for t in range(p):
            keep = [a for a in range(p + 1) if a != t + 1]
            Gs = [[G[a][c] for c in keep] for a in keep]
            bs = [G[a][t + 1] for a in keep]
            self.w.append((keep, solve(Gs, bs, LAMBDA)))
        # Typical prediction error per column (standardized units).
        self.rs = []
        for t in range(p):
            res = [self.pred_std(z, t) - z[t + 1] for z in Z]
            self.rs.append(math.sqrt(mean([r * r for r in res])) or 1e-6)

    def std_row(self, x):
        return [(v - m) / s for v, m, s in zip(x, self.mu, self.sd)]

    def pred_std(self, z, t):
        keep, w = self.w[t]
        return sum(wi * z[a] for wi, a in zip(w, keep))

    def surprises(self, x, skip=()):
        """List of (surprise, column, predicted value) for one row."""
        z = [1.0] + self.std_row(x)
        out = []
        for t in range(self.p):
            if t in skip:
                continue
            ps = self.pred_std(z, t)
            s = abs(z[t + 1] - ps) / self.rs[t]
            out.append((s, t, self.mu[t] + self.sd[t] * ps))
        out.sort(key=lambda u: -u[0])
        return out


def hard_checks(raw, vals, header, gk):
    issues = []
    for j, h in enumerate(header):
        v = vals[j]
        txt = raw[j] if j < len(raw) else ""
        if v is None:
            if txt == "":
                issues.append((HARD * 0.5, f"{h} missing"))
            else:
                issues.append((HARD * 2, f"{h} not a number ({txt!r})"))
            continue
        if h == AGE:
            if v < 15 or v > 45:
                issues.append((HARD + abs(v - 30), f"{h} = {v:g} (impossible age)"))
        elif h in STAR_SCALE:
            if v < 1 or v > 5:
                issues.append((HARD + abs(v - 3), f"{h} = {v:g} (must be 1-5)"))
        elif v < 1 or v > 99:
            issues.append((HARD + min(abs(v - 50), 1000), f"{h} = {v:g} (must be 1-99)"))
        fractional_ok = h in GKS and not gk
        if not fractional_ok and abs(v - round(v)) > 1e-6:
            issues.append((HARD * 0.6, f"{h} = {v:g} (should be a whole number)"))
    issues.sort(key=lambda u: -u[0])
    return issues


def main():
    header, raw_train = load_raw(DATA)
    idx = {h: j for j, h in enumerate(header)}
    ncol = len(header)
    train = []
    for r in raw_train:
        vals = [to_float(c) for c in r] + [None] * (ncol - len(r))
        train.append(vals[:ncol])

    # Models for goalkeepers and outfield players.
    models, means = {}, {}
    all_means = [mean([r[j] for r in train if r[j] is not None]) for j in range(ncol)]
    train_scores = []
    for g in (True, False):
        mem = [r for r in train if is_gk(r, idx) == g]
        if len(mem) < 30:
            mem = train
        mns = [mean([r[j] for r in mem if r[j] is not None]) if any(
            r[j] is not None for r in mem) else all_means[j] for j in range(ncol)]
        X = [[r[j] if r[j] is not None else mns[j] for j in range(ncol)] for r in mem]
        models[g] = GroupModel(X)
        means[g] = mns
        for x in X:
            train_scores.append(models[g].surprises(x)[0][0])
    train_scores.sort()
    thr = max(MIN_THRESHOLD,
              train_scores[min(len(train_scores) - 1, int(0.995 * len(train_scores)))])

    sh, sraw = load_raw(SUSPECT)
    sidx = {h: j for j, h in enumerate(sh)}
    print(f"Learned stat relationships from {len(train)} players in {DATA}")
    print(f"Checking {len(sraw)} reports from {SUSPECT}")
    print(f"Suspect threshold (99.5% of clean-data scores, at least "
          f"{MIN_THRESHOLD:g}): {thr:.2f}\n")

    results = []
    for k, r in enumerate(sraw):
        raw = [(r[sidx[h]] if h in sidx and sidx[h] < len(r) else "") for h in header]
        vals = [to_float(c) for c in raw]
        g = is_gk(vals, idx)
        issues = hard_checks(raw, vals, header, g)
        model, mns = models[g], means[g]
        bad = {j for j, v in enumerate(vals) if v is None}
        x = [mns[j] if v is None else v for j, v in enumerate(vals)]
        sur = model.surprises(x, skip=bad)
        reasons = list(issues)
        for s, t, pv in sur[:2]:
            if s >= thr:
                reasons.append((s, f"{header[t]} = {x[t]:g}, expected about "
                                   f"{pv:.0f} (surprise {s:.1f})"))
        reasons.sort(key=lambda u: -u[0])
        score = max([sur[0][0] if sur else 0.0] + [u[0] for u in issues])
        results.append((score, k, g, reasons))

    results.sort(key=lambda u: (-u[0], u[1]))
    suspects = [u for u in results if u[0] >= thr][:TOP_N]

    print(f"{'rank':>4} {'row':>5} {'GK':>3} {'score':>7}  why")
    for n, (score, k, g, reasons) in enumerate(suspects, 1):
        why = "; ".join(m for _, m in reasons[:2]) or "unusual combination of stats"
        print(f"{n:>4} {k:>5} {'yes' if g else '':>3} {score:>7.1f}  {why}")
    if not suspects:
        print("  (no report looks like a data entry error)")

    print(f"\n{len([u for u in results if u[0] >= thr])} of {len(results)} reports "
          f"look like data entry errors; the top {len(suspects)} are listed.")
    print("Most normal reports score below "
          f"{train_scores[len(train_scores) // 2]:.1f}. "
          "Check the flagged values against the original scouting notes.")
    print()
    print(json.dumps({"suspects": [u[1] for u in suspects]}))


if __name__ == "__main__":
    main()
