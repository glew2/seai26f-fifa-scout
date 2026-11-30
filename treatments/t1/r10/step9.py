"""Step 9: "Spot a player whose stats look like a data entry error".

Approach (no labels are needed, so none are bought):
  1. Read the free columns of the 1,000 pool players and of the 100 new
     suspect reports. The goals are hidden, so only the free columns are used.
  2. Learn how the stats hang together, using the pool only. Most stats are
     strongly tied to the others. For example, PAC follows Acceleration and
     Sprint Speed, SHO follows Finishing and Shot Power, and the GK stats
     move together. For every free column, fit a ridge regression that
     predicts it from all the other free columns.
     - Pool rows with extreme residuals (which may be errors themselves) are
       trimmed, and the model is refitted.
     - The residual scale comes from the median absolute deviation, so a few
       bad pool rows cannot inflate it.
  3. Score each suspect report:
       - For each column, |value - predicted| / residual scale. A
         typo-sized error in one stat shows up as a huge z in that column.
       - Hard rule breaks add a large bonus:
           * a missing or non-numeric value;
           * a value outside the possible range (0-99 stats, 1-5 stars);
           * a fractional value in a column that is always whole in the pool;
           * a value far outside the range seen in the pool.
     The suspicion score is the largest of these. The column that triggers
     it is reported as the likely error.
  4. Report the reports whose score clears a strict threshold, most
     suspicious first, up to 10. If none clear it, report only the single
     worst one.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
LAM = 1.0
TRIM_Z = 6.0
FLAG_Z = 5.0
MAX_OUT = 10
MIN_SCALE_RAW = 0.5
HARD = 100.0


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    body = [r for r in rows[1:] if r and any(x.strip() for x in r)]
    keys = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    idx = {h: i for i, h in enumerate(header)}
    out, bad = [], []
    for r in body:
        d, b = {}, []
        for k in keys:
            i = idx[k]
            s = r[i].strip() if i < len(r) else ""
            try:
                v = float(s)
                if math.isnan(v) or math.isinf(v):
                    raise ValueError
                d[k] = v
            except ValueError:
                d[k] = None
                b.append(k)
        out.append(d)
        bad.append(b)
    return keys, out, bad


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            continue
        for r in range(c + 1, n):
            f = M[r][c] / piv
            if f:
                Mr, Mc = M[r], M[c]
                for k in range(c, n + 1):
                    Mr[k] -= f * Mc[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
    return x


def median(v):
    s = sorted(v)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def fit_models(Zrows, d):
    """For each column j, ridge regression of z_j on the other z's.
    Returns a list of (weights over other cols, other col indices)."""
    n = len(Zrows)
    C = [[0.0] * d for _ in range(d)]
    for z in Zrows:
        for a in range(d):
            za = z[a]
            if za == 0.0:
                continue
            Ca = C[a]
            for b in range(a, d):
                Ca[b] += za * z[b]
    for a in range(d):
        for b in range(a):
            C[a][b] = C[b][a]
    models = []
    for j in range(d):
        oth = [k for k in range(d) if k != j]
        A = [[C[a][b] / n for b in oth] for a in oth]
        for t in range(len(oth)):
            A[t][t] += LAM * len(oth) / n
        rhs = [C[a][j] / n for a in oth]
        models.append((solve(A, rhs), oth))
    return models


def predict_all(models, z):
    return [sum(w * z[k] for w, k in zip(ws, oth)) for ws, oth in models]


def main():
    keys, pool, _ = read(DATA)
    skeys, sus, sbad = read(SUSPECT)
    d = len(keys)
    print(f"Loaded {len(pool)} pool players and {len(sus)} suspect reports "
          f"({d} free columns).")

    # Pool statistics (fill pool gaps with medians).
    med = {}
    for k in keys:
        med[k] = median([r[k] for r in pool if r[k] is not None])
    P = [[(r[k] if r[k] is not None else med[k]) for k in keys] for r in pool]
    mu = [sum(p[j] for p in P) / len(P) for j in range(d)]
    sd = []
    for j in range(d):
        v = sum((p[j] - mu[j]) ** 2 for p in P) / len(P)
        sd.append(math.sqrt(v) if v > 1e-12 else 1.0)
    pmin = [min(p[j] for p in P) for j in range(d)]
    pmax = [max(p[j] for p in P) for j in range(d)]
    integral = [all(abs(p[j] - round(p[j])) < 1e-9 for p in P) for j in range(d)]

    def zvec(x):
        return [(x[j] - mu[j]) / sd[j] for j in range(d)]

    Zp = [zvec(p) for p in P]

    # Fit, trim outlying pool rows, refit.
    keep = list(range(len(Zp)))
    scale = [1.0] * d
    models = None
    for it in range(3):
        models = fit_models([Zp[i] for i in keep], d)
        res = [[Zp[i][j] - pr for j, pr in enumerate(predict_all(models, Zp[i]))]
               for i in range(len(Zp))]
        scale = []
        for j in range(d):
            r = [res[i][j] for i in keep]
            m = median(r)
            s = 1.4826 * median([abs(x - m) for x in r])
            scale.append(max(s, MIN_SCALE_RAW / sd[j], 1e-6))
        new_keep = [i for i in range(len(Zp))
                    if max(abs(res[i][j]) / scale[j] for j in range(d)) < TRIM_Z]
        print(f"  fit pass {it + 1}: trained on {len(keep)} pool rows; "
              f"{len(Zp) - len(new_keep)} pool rows look odd")
        if new_keep == keep or len(new_keep) < 0.5 * len(Zp):
            break
        keep = new_keep

    # Score suspect reports.
    results = []
    for t, r in enumerate(sus):
        reasons = []
        x = [(r.get(k) if r.get(k) is not None else med[k]) for k in keys]
        hard = 0.0
        for k in sbad[t]:
            if k in keys:
                reasons.append((HARD, f"{k} missing/non-numeric"))
        for j, k in enumerate(keys):
            v = r.get(k)
            if v is None:
                continue
            if k in ("Weak foot", "Skill moves"):
                lo, hi = 1.0, 5.0
            else:
                lo, hi = 0.0, 99.0
            if v < lo or v > hi:
                reasons.append((HARD + abs(v - (lo if v < lo else hi)),
                                f"{k}={v:g} outside possible range {lo:g}-{hi:g}"))
            elif integral[j] and abs(v - round(v)) > 1e-9:
                reasons.append((HARD * 0.6, f"{k}={v:g} not a whole number"))
            span = pmax[j] - pmin[j]
            if v > pmax[j] + 0.25 * span or v < pmin[j] - 0.25 * span:
                reasons.append((HARD * 0.5, f"{k}={v:g} far outside pool range "
                                f"{pmin[j]:g}-{pmax[j]:g}"))
        z = zvec(x)
        pred = predict_all(models, z)
        for j, k in enumerate(keys):
            if r.get(k) is None:
                continue
            zz = abs(z[j] - pred[j]) / scale[j]
            exp_raw = mu[j] + pred[j] * sd[j]
            reasons.append((zz, f"{k}={x[j]:g} but stats imply ~{exp_raw:.0f} "
                                f"(z={zz:.1f})"))
        reasons.sort(key=lambda a: -a[0])
        results.append((reasons[0][0], t, reasons[:3]))

    results.sort(key=lambda a: -a[0])
    print("\nMost unusual reports:")
    print(f"{'row':>4} {'score':>8}  reason")
    for s, t, rs in results[:15]:
        print(f"{t:>4} {s:>8.1f}  {rs[0][1]}")
        for s2, why in rs[1:]:
            if s2 >= FLAG_Z:
                print(f"{'':>14}{why}")

    suspects = [t for s, t, _ in results if s >= FLAG_Z][:MAX_OUT]
    if not suspects and results:
        suspects = [results[0][1]]
    print(f"\nSuspected data entry errors (score >= {FLAG_Z:g}): {suspects}")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
