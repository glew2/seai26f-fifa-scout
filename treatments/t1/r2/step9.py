"""step9.py - "Spot a player whose stats look like a data entry error".

Checks the 100 new reports in suspect_reports.csv for values that look mistyped.
No labels are needed: OVR+ and Age- are hidden in the suspect file, and the oracle
can only label scout1000 rows. So the check uses the free columns only, and the
oracle budget is left untouched.

Approach:
1. Learn what normal stat profiles look like from the 1,000 scout1000 players.
   For every free column, fit a ridge regression that predicts it from all the
   other free columns. Stats are strongly linked (PAC with Acceleration and
   Sprint Speed, the GK columns with each other, and so on), so a typo in one
   column shows up as a large residual in that column.
2. The fit is made robust. Training rows with huge residuals are dropped and the
   model is refit once. The residual scale is the MAD of the training residuals,
   with a floor of 0.5 points.
3. Score each suspect report:
   - the largest robust residual z over its columns,
   - plus a range penalty for values outside the range seen in scout1000
     (e.g. 0-99 stats above 99, or star ratings outside 1-5), or non-integer
     star ratings,
   - plus a flag for unreadable or missing values.
4. Flag reports whose score is above the 99.5th percentile of the same score
   computed on scout1000. Rank them by score, most suspicious first, and keep at
   most 10. Each flag names the column that looks wrong, its value, and the value
   the other stats suggest.
"""
import csv
import json
import math
import os
import sys

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
LAM = 1.0
DROP_Z = 6.0
SD_FLOOR = 0.5
TRAIN_Q = 0.995
MIN_THR = 5.0
MAX_OUT = 10
STAR_COLS = ("Weak foot", "Skill moves")


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    return header, rows


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def median(v):
    s = sorted(v)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def gram(Z, rows, d):
    G = [[0.0] * d for _ in range(d)]
    for i in rows:
        z = Z[i]
        for a in range(d):
            za = z[a]
            if za:
                Ga = G[a]
                for b in range(d):
                    Ga[b] += za * z[b]
    return G


def fit_all(Z, rows, d):
    """For each column j, ridge weights predicting z_j from the other columns."""
    G = gram(Z, rows, d)
    models = []
    for j in range(d):
        others = [k for k in range(d) if k != j]
        A = [[G[a][b] + (LAM if a == b else 0.0) for b in others] for a in others]
        b = [G[a][j] for a in others]
        w = solve(A, b)
        models.append((others, w))
    return models


def predict_col(models, z, j):
    others, w = models[j]
    return sum(wk * z[k] for wk, k in zip(w, others))


def main():
    header, rows = read(DATA)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header if h not in goals]
    idx = {h: i for i, h in enumerate(header)}
    d = len(feats)

    X = [[to_float(row[idx[h]]) if idx[h] < len(row) else None for h in feats]
         for row in rows]
    n = len(X)
    means, lo, hi = [], [], []
    for j in range(d):
        vals = [x[j] for x in X if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
        lo.append(min(vals) if vals else 0.0)
        hi.append(max(vals) if vals else 0.0)
    for x in X:
        for j in range(d):
            if x[j] is None:
                x[j] = means[j]
    mu = [sum(x[j] for x in X) / n for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / n) or 1.0 for j in range(d)]

    def std(x):
        return [(x[j] - mu[j]) / sd[j] for j in range(d)]

    Z = [std(x) for x in X]

    # ---- 1-2. robust per-column regressions ----
    rows_used = list(range(n))
    models = fit_all(Z, rows_used, d)
    res = [[(Z[i][j] - predict_col(models, Z[i], j)) * sd[j] for j in range(d)]
           for i in range(n)]
    scale = []
    for j in range(d):
        r = [res[i][j] for i in range(n)]
        m = median(r)
        scale.append(max(SD_FLOOR, 1.4826 * median([abs(t - m) for t in r])))
    bad = {i for i in range(n) if max(abs(res[i][j]) / scale[j] for j in range(d)) > DROP_Z}
    if bad and len(bad) < n // 5:
        rows_used = [i for i in range(n) if i not in bad]
        models = fit_all(Z, rows_used, d)
        res = [[(Z[i][j] - predict_col(models, Z[i], j)) * sd[j] for j in range(d)]
               for i in range(n)]
        scale = []
        for j in range(d):
            r = [res[i][j] for i in rows_used]
            m = median(r)
            scale.append(max(SD_FLOOR, 1.4826 * median([abs(t - m) for t in r])))

    star_j = {j for j, h in enumerate(feats) if h in STAR_COLS}

    def score_row(raw):
        """raw: list of floats or None. Returns (score, reasons)."""
        reasons = []
        extra = 0.0
        x = []
        for j in range(d):
            v = raw[j]
            if v is None:
                extra += 3.0
                reasons.append((3.0, f"{feats[j]} missing/unreadable", j, None, None))
                x.append(means[j])
            else:
                x.append(v)
        for j in range(d):
            v = raw[j]
            if v is None:
                continue
            span = max(1.0, hi[j] - lo[j])
            if v > hi[j] or v < lo[j]:
                out = (v - hi[j]) if v > hi[j] else (lo[j] - v)
                pen = 5.0 + 10.0 * out / span
                extra += pen
                reasons.append((pen, f"{feats[j]}={v:g} outside seen range "
                                     f"{lo[j]:g}-{hi[j]:g}", j, v, None))
            if j in star_j and abs(v - round(v)) > 1e-9:
                extra += 5.0
                reasons.append((5.0, f"{feats[j]}={v:g} is not a whole star rating",
                                j, v, None))
        z = std(x)
        zres = []
        for j in range(d):
            p = predict_col(models, z, j) * sd[j] + mu[j]
            zr = (x[j] - p) / scale[j]
            zres.append((abs(zr), j, x[j], p))
        zres.sort(reverse=True)
        top = zres[0]
        reasons.append((top[0], f"{feats[top[1]]}={top[2]:g} but other stats suggest "
                                f"~{top[3]:.0f}", top[1], top[2], top[3]))
        reasons.sort(key=lambda t: -t[0])
        return top[0] + extra, reasons

    train_scores = sorted(score_row(X[i])[0] for i in range(n))
    thr = max(MIN_THR, train_scores[min(n - 1, int(TRAIN_Q * n))])

    # ---- 3. score suspect reports ----
    s_header, s_rows = read(SUSPECT)
    sidx = {h: i for i, h in enumerate(s_header)}
    results = []
    for r, row in enumerate(s_rows):
        raw = []
        for h in feats:
            k = sidx.get(h)
            raw.append(to_float(row[k].strip()) if k is not None and k < len(row) else None)
        s, reasons = score_row(raw)
        results.append((s, r, reasons))
    results.sort(key=lambda t: -t[0])
    flagged = [t for t in results if t[0] > thr][:MAX_OUT]

    print(f"Checked {len(s_rows)} reports against {n} scout1000 profiles "
          f"(no labels bought).")
    print(f"Each column is predicted from the others; a report is suspect if its "
          f"score > {thr:.1f}")
    print(f"(the {TRAIN_Q * 100:.1f}th percentile of the same score on scout1000).")
    print()
    print(f"{'row':>4} {'score':>7}  most suspicious entry")
    for s, r, reasons in results[:15]:
        mark = "SUSPECT" if s > thr else "-"
        print(f"{r:>4} {s:>7.1f}  {reasons[0][1]}  [{mark}]")
    print()
    if flagged:
        print(f"Suspected data entry errors ({len(flagged)}):")
        for s, r, reasons in flagged:
            print(f"  row {r}: " + "; ".join(t[1] for t in reasons[:2]))
    else:
        print("No report stands out as a likely data entry error.")
    sys.stdout.flush()
    print(json.dumps({"suspects": [r for _, r, _ in flagged]}))


if __name__ == "__main__":
    main()
