"""Step 4: flag streaming scouting reports that are worth a closer look.

The scout gets new reports one at a time and wants an answer for each one
right away. Each decision uses only fifa1000.csv and the reports already seen.

How it works:
  1. Reference pool = the 1,000 players in fifa1000.csv. After each report is
     decided, it is added to the pool. Later reports are then judged against
     everything seen so far.
  2. For each incoming report:
       a. The data are cleaned. Non-numeric values, or values outside a
          sensible range (age 14-45, OVR 1-99), are treated as missing.
       b. If OVR+ is missing, it is estimated from the other stats. The
          estimate uses a linear ridge model trained on fifa1000.csv, the
          same idea as step 2.
       c. As in step 1, a quadratic OVR-by-age curve is fitted on the current
          pool. The residual is turned into a z-score: how unusual this
          rating is for this age.
  3. A report is flagged if the player is young (age <= 23) and at least one
     of these holds:
       - z >= Z_CUT. The player is far better than normal for his age.
       - The player is on the Pareto front of (max OVR, min Age) among
         everyone seen so far. No one in the pool is both younger-or-equal
         and better-or-equal.
     A report with an unknown age is never flagged, because age cannot be
     judged.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
Z_CUT = 1.0
RIDGE_LAMBDA = 1.0


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            r = r + [""] * (len(header) - len(r))
            rows.append({h: to_float(r[j]) for j, h in enumerate(header)})
    return header, rows


def clean(r):
    a = r.get(AGE)
    if a is not None and not (14 <= a <= 45):
        r[AGE] = None
    o = r.get(TARGET)
    if o is not None and not (1 <= o <= 99):
        r[TARGET] = None
    return r


def solve(a, b):
    n = len(b)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            if f:
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


class OvrEstimator:
    """Linear ridge on standardized stats. Used only when OVR+ is missing."""

    def __init__(self, rows, feats):
        self.feats = feats
        self.mean, self.sd = {}, {}
        for c in feats:
            vals = [r[c] for r in rows if r.get(c) is not None]
            mu = sum(vals) / len(vals) if vals else 0.0
            var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)
            self.mean[c], self.sd[c] = mu, (var ** 0.5) or 1.0
        X = [self.vec(r) for r in rows]
        y = [r[TARGET] for r in rows]
        p = len(X[0])
        A = [[0.0] * p for _ in range(p)]
        b = [0.0] * p
        for x, yi in zip(X, y):
            for i in range(p):
                b[i] += x[i] * yi
                for j in range(i, p):
                    A[i][j] += x[i] * x[j]
        for i in range(p):
            for j in range(i):
                A[i][j] = A[j][i]
            if i > 0:
                A[i][i] += RIDGE_LAMBDA
        self.w = solve(A, b)
        self.lo, self.hi = min(y), max(y)

    def vec(self, r):
        out = [1.0]
        for c in self.feats:
            v = r.get(c)
            if v is None:
                v = self.mean[c]
            out.append((v - self.mean[c]) / self.sd[c])
        return out

    def predict(self, r):
        g = sum(w * x for w, x in zip(self.w, self.vec(r)))
        return min(max(g, self.lo), self.hi)


def fit_quadratic(xs, ys):
    mx = sum(xs) / len(xs)
    s = [[0.0] * 3 for _ in range(3)]
    t = [0.0] * 3
    for x, y in zip(xs, ys):
        d = x - mx
        v = [1.0, d, d * d]
        for i in range(3):
            t[i] += v[i] * y
            for j in range(3):
                s[i][j] += v[i] * v[j]
    c = solve(s, t)
    return lambda x: c[0] + c[1] * (x - mx) + c[2] * (x - mx) ** 2


def main():
    header, train = load(DATA_PATH)
    _, stream = load(STREAM_PATH)
    train = [clean(r) for r in train]
    train = [r for r in train
             if r.get(TARGET) is not None and r.get(AGE) is not None]
    feats = [c for c in header if c != TARGET]
    estimator = OvrEstimator(train, feats)

    pool_age = [r[AGE] for r in train]
    pool_ovr = [r[TARGET] for r in train]

    print(f"Loaded {len(train)} reference players from {DATA_PATH}")
    print(f"Streaming {len(stream)} reports from {STREAM_PATH}")
    print(f"Rule: age <= {YOUNG_MAX_AGE} and (z >= {Z_CUT} or on the "
          f"OVR/Age Pareto front of everyone seen so far)\n")
    print(f"{'row':>4} {'age':>4} {'OVR':>6} {'expect':>7} {'z':>6} "
          f"{'pareto':>6}  decision")

    flagged = []
    for i, r in enumerate(stream):
        r = clean(r)
        age = r.get(AGE)
        ovr = r.get(TARGET)
        est = ovr is None
        if est:
            ovr = estimator.predict(r)

        expected = fit_quadratic(pool_age, pool_ovr)
        resid = [o - expected(a) for o, a in zip(pool_ovr, pool_age)]
        mr = sum(resid) / len(resid)
        sd = (sum((x - mr) ** 2 for x in resid) / (len(resid) - 1)) ** 0.5 or 1.0

        flag = False
        z = None
        pareto = False
        if age is not None:
            z = (ovr - expected(age) - mr) / sd
            pareto = not any(
                o >= ovr and a <= age and (o > ovr or a < age)
                for o, a in zip(pool_ovr, pool_age))
            flag = age <= YOUNG_MAX_AGE and (z >= Z_CUT or pareto)

        if flag:
            flagged.append(i)
        ovr_s = f"{ovr:.1f}{'*' if est else ' '}"
        age_s = f"{age:.0f}" if age is not None else "?"
        exp_s = f"{expected(age):.1f}" if age is not None else "-"
        z_s = f"{z:+.2f}" if z is not None else "-"
        print(f"{i:>4} {age_s:>4} {ovr_s:>6} {exp_s:>7} {z_s:>6} "
              f"{'yes' if pareto else '':>6}  "
              f"{'LOOK CLOSER' if flag else 'pass'}"
              f"{'' if age is not None else ' (age unknown)'}")

        # The decision is made; now this report joins the reference pool.
        if age is not None:
            pool_age.append(age)
            pool_ovr.append(ovr)

    print(f"\n(* = OVR+ missing in report, estimated from other stats)")
    print(f"Flagged {len(flagged)} of {len(stream)} reports: {flagged}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
