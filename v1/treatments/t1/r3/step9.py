"""Step 9: Spot players whose stats look like a data entry error.

Approach:
  1. Load fifa1000.csv as the clean reference. Load suspect_reports.csv
     (100 new reports, same columns). Row numbers count data rows from 0.
  2. Hard checks catch values that cannot be right:
       - a value that is missing or not a number;
       - a rating stat outside 0..99;
       - an age outside 15..45;
       - weak foot or skill moves outside 1..5;
       - a fraction in a column that is always a whole number.
         GK columns are left out of this check, because outfield players
         have fractional GK values.
  3. Soft checks catch values that are possible but do not fit the rest of
     the player's stats. FIFA stats move together. For example, PAC is built
     from Acceleration and Sprint Speed, and OVR follows the detailed stats.
       - Keepers and outfield players are kept apart. Keepers are detected
         as in earlier steps: their face stats equal their GK stats.
       - For each column, a ridge regression predicts it from all the other
         columns. It is fitted on the reference players of the same group.
         One shared correlation matrix makes this fast.
       - Each value's surprise = (value - prediction) / typical error.
         The typical error is measured on the reference players.
       - A report's score is its largest surprise. A single mistyped value
         stands out as one column with a huge surprise.
  4. Suspects: any hard error, or a score above the 99.5th percentile of the
     reference players' own scores (and at least Z_MIN). They are ranked by
     score, most suspicious first, and at most 10 are kept.
"""
import csv
import json
import os
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
TARGET = "OVR+"
AGE = "Age-"
FACE6 = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
FACE5 = FACE6[:5]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STARS = ["Weak foot", "Skill moves"]
LAM = 0.02          # ridge penalty on the correlation scale
REF_Q = 0.995       # reference quantile for the soft bar
Z_MIN = 5.0         # soft bar never below this many typical errors
HARD_SCORE = 1000.0
TOP_N = 10
MIN_GROUP = 30


def parse(v):
    """Return (value, problem). value is a float or None."""
    if v is None:
        return None, "missing"
    s = v.strip()
    if s in ("", "?"):
        return None, "missing"
    try:
        x = float(s)
    except ValueError:
        return None, f"not a number ({s!r})"
    if x != x or x in (float("inf"), float("-inf")):
        return None, f"not a number ({s!r})"
    return x, None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in reader.fieldnames if c is not None]
        rows, probs = [], []
        for r in reader:
            row, pr = {}, {}
            clean = {k.strip(): v for k, v in r.items() if k is not None}
            for c in cols:
                x, p = parse(clean.get(c))
                if p:
                    pr[c] = p
                else:
                    row[c] = x
            rows.append(row)
            probs.append(pr)
    return cols, rows, probs


def is_gk(r):
    hits = 0
    for a, b in zip(FACE5, GKS):
        x, y = r.get(a), r.get(b)
        if x is not None and y is not None and abs(x - y) < 0.5:
            hits += 1
    return hits >= 4


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        if abs(p) < 1e-12:
            continue
        rowc = M[col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / p
                rowr = M[r]
                for c in range(col, n + 1):
                    rowr[c] -= f * rowc[c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return float("inf")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class Model:
    """Predicts every column from all the other columns (ridge regression)."""

    def __init__(self, name, X, cols):
        self.name = name
        self.cols = cols
        n, d = len(X), len(cols)
        self.n = n
        self.mu = [sum(r[j] for r in X) / n for j in range(d)]
        self.sd = []
        for j in range(d):
            s = (sum((r[j] - self.mu[j]) ** 2 for r in X) / n) ** 0.5
            self.sd.append(s if s > 1e-9 else 1.0)
        Z = [[(r[j] - self.mu[j]) / self.sd[j] for j in range(d)] for r in X]
        R = [[0.0] * d for _ in range(d)]
        for z in Z:
            for j in range(d):
                zj = z[j]
                if zj == 0.0:
                    continue
                Rj = R[j]
                for k in range(j, d):
                    Rj[k] += zj * z[k]
        for j in range(d):
            for k in range(j, d):
                R[j][k] /= n
                R[k][j] = R[j][k]
        self.beta = []
        for c in range(d):
            others = [j for j in range(d) if j != c]
            A = [[R[a][b] + (LAM if a == b else 0.0) for b in others] for a in others]
            b = [R[a][c] for a in others]
            w = solve(A, b)
            full = [0.0] * d
            for j, wj in zip(others, w):
                full[j] = wj
            self.beta.append(full)
        # Typical error per column, measured on the reference players.
        res = [[x[c] - self.predict_col(z, c) for c in range(d)] for x, z in zip(X, Z)]
        self.err = []
        for c in range(d):
            rc = [r[c] for r in res]
            sdv = statistics.pstdev(rc)
            med = statistics.median(rc)
            mad = 1.4826 * statistics.median(abs(v - med) for v in rc)
            self.err.append(max(sdv, mad, 0.5))
        self.ref_scores = [self.score_z(x)[0] for x in X]

    def predict_col(self, z, c):
        s = sum(b * zj for b, zj in zip(self.beta[c], z))
        return self.mu[c] + self.sd[c] * s

    def standardize(self, x):
        return [(x[j] - self.mu[j]) / self.sd[j] for j in range(len(x))]

    def score_z(self, x, skip=()):
        z = self.standardize(x)
        out = []
        for c in range(len(x)):
            if c in skip:
                continue
            p = self.predict_col(z, c)
            out.append(((x[c] - p) / self.err[c], c, x[c], p))
        best = max(out, key=lambda t: abs(t[0])) if out else (0.0, -1, 0.0, 0.0)
        return abs(best[0]), sorted(out, key=lambda t: -abs(t[0]))


def hard_checks(row, probs, cols, int_cols):
    issues = [f"{c}: {p}" for c, p in probs.items()]
    for c in cols:
        v = row.get(c)
        if v is None:
            continue
        if c == AGE:
            if not 15 <= v <= 45:
                issues.append(f"{c}={v:g} outside 15..45")
        elif c in STARS:
            if not 1 <= v <= 5:
                issues.append(f"{c}={v:g} outside 1..5")
        elif not 0 <= v <= 99:
            issues.append(f"{c}={v:g} outside 0..99")
        if c in int_cols and abs(v - round(v)) > 1e-9:
            issues.append(f"{c}={v:g} is not a whole number")
    return issues


def main():
    cols, ref, ref_probs = load(DATA)
    scols, sus, sus_probs = load(SUSPECT)
    ref = [r for r, p in zip(ref, ref_probs) if not p]
    print(f"Reference: {len(ref)} clean players from {DATA}")
    print(f"Reports to check: {len(sus)} from {SUSPECT}")

    int_cols = {c for c in cols if c not in GKS
                and all(abs(r[c] - round(r[c])) < 1e-9 for r in ref)}

    ref_gk = [is_gk(r) for r in ref]
    n_gk = sum(ref_gk)
    split = n_gk >= MIN_GROUP and len(ref) - n_gk >= MIN_GROUP
    models = {}
    if split:
        for name, flag in (("keeper", True), ("outfield", False)):
            X = [[r[c] for c in cols] for r, g in zip(ref, ref_gk) if g == flag]
            models[flag] = Model(name, X, cols)
    else:
        m = Model("all", [[r[c] for c in cols] for r in ref], cols)
        models[True] = models[False] = m
    print(f"Goalkeepers in reference: {n_gk} (separate models: {'yes' if split else 'no'})")

    ref_all = []
    for m in {id(m): m for m in models.values()}.values():
        ref_all.extend(m.ref_scores)
    bar = max(Z_MIN, quantile(ref_all, REF_Q))
    print(f"Soft bar: largest surprise >= {bar:.2f} typical errors "
          f"({REF_Q:.1%} of reference players stay below it)")

    results = []
    for i, (r, pr) in enumerate(zip(sus, sus_probs)):
        issues = hard_checks(r, pr, cols, int_cols)
        gk = is_gk(r)
        m = models[gk]
        x, skip = [], set()
        for j, c in enumerate(cols):
            v = r.get(c)
            if v is None:
                v = m.mu[j]
                skip.add(j)
            x.append(v)
        soft, detail = m.score_z(x, skip)
        score = soft + (HARD_SCORE if issues else 0.0)
        results.append((score, soft, i, gk, issues, detail[:3]))

    ranked = sorted(results, key=lambda t: (-t[0], t[2]))
    suspects = [t for t in ranked if t[4] or t[1] >= bar][:TOP_N]

    print("\nSurprise scores, top 15 reports (largest |value - prediction| / typical error):")
    print(f"{'row':>5} {'GK':>3} {'score':>7} {'hard':>5}  worst columns (value vs expected)")
    for score, soft, i, gk, issues, det in ranked[:15]:
        worst = "; ".join(f"{cols[c]} {v:g} vs {p:.1f} ({z:+.1f})" for z, c, v, p in det)
        print(f"{i:>5} {'Y' if gk else '':>3} {soft:>7.2f} {len(issues):>5}  {worst}")

    print("\nLikely data entry errors (most suspicious first):")
    if not suspects:
        print("  none found")
    for k, (score, soft, i, gk, issues, det) in enumerate(suspects, 1):
        z, c, v, p = det[0]
        print(f"  {k:>2}. row {i}: ", end="")
        if issues:
            print("impossible value(s): " + "; ".join(issues[:3]))
        else:
            print(f"{cols[c]} = {v:g}, but his other stats suggest about {p:.0f} "
                  f"({soft:.1f} typical errors off)")
    print("\n'score' = the largest surprise among the player's columns. A typo makes one"
          " column disagree sharply with all the stats it should follow.")

    print(json.dumps({"suspects": [t[2] for t in suspects]}))


if __name__ == "__main__":
    main()
