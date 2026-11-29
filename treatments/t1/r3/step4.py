"""step4.py - Flag incoming scouting reports that are worth a closer look, one at a time.

Approach:
  1. Use the free stats of the 1,000 pool players to build FIFA-style
     position ratings (as in step 2), plus all raw stats.
  2. Spend at most 50 labels on pool players. They are spread evenly across
     the best-position rating, and within each slice we pick the player who is
     most different from those already chosen. This covers the whole range.
  3. Fit two ridge models, one for OVR+ and one for Age-. Feature set and
     lambda are chosen by closed-form leave-one-out error (kernel form, fast).
  4. Score every pool player as z(pred OVR) - z(pred Age), using pool stats.
     The flag threshold is the 90th percentile of the pool scores. A report
     must also have a predicted OVR at or above the pool median.
  5. Stream reports are read one by one, in file order. Each one is scored
     with the fixed models and threshold and decided right away. No report
     looks at reports that come after it.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")
TOP_SHARE = 0.10

POS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10, "Shot Power": 10,
           "Reactions": 8, "Dribbling": 7, "Ball Control": 10, "Volleys": 2,
           "Long Shots": 3, "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14, "Short Passing": 9,
          "Acceleration": 7, "Sprint Speed": 6, "Agility": 3, "Reactions": 7,
          "Positioning": 9, "Vision": 6, "Finishing": 10, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15, "Dribbling": 13,
            "Positioning": 9, "Reactions": 7, "Agility": 3, "Long Shots": 5,
            "Finishing": 7, "Shot Power": 5, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13, "Ball Control": 14,
           "Dribbling": 7, "Reactions": 8, "Interceptions": 5, "Positioning": 6,
           "Standing Tackle": 5, "Stamina": 6, "Long Shots": 4},
    "FB": {"Sliding Tackle": 14, "Standing Tackle": 11, "Interceptions": 12,
           "Def Awareness": 8, "Crossing": 9, "Short Passing": 7, "Ball Control": 7,
           "Sprint Speed": 7, "Acceleration": 5, "Reactions": 8, "Stamina": 8,
           "Heading Accuracy": 4},
    "CB": {"Def Awareness": 17, "Standing Tackle": 17, "Sliding Tackle": 13,
           "Heading Accuracy": 10, "Strength": 10, "Interceptions": 13, "Aggression": 7,
           "Reactions": 5, "Jumping": 3, "Short Passing": 5, "Ball Control": 4},
    "GK": {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5, "GK Positioning": 21,
           "GK Reflexes": 21, "Reactions": 11},
}
MAIN6 = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")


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


def row_values(idx, r, names):
    v = []
    for n in names:
        k = idx.get(n)
        v.append(to_float(r[k]) if k is not None and k < len(r) else None)
    return v


def engineer(names, x):
    idx = {n: k for k, n in enumerate(names)}
    feats = []
    for w in POS.values():
        tot = s = 0.0
        for a, wt in w.items():
            if a in idx:
                s += wt * x[idx[a]]
                tot += wt
        feats.append(s / tot if tot else 0.0)
    main = [x[idx[c]] for c in MAIN6 if c in idx]
    mm = sum(main) / len(main) if main else 0.0
    return [max(feats)] + feats + [mm]


def inverse(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        inv = 1.0 / piv
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                Mr, Mc = M[r], M[c]
                for k in range(2 * n):
                    Mr[k] -= f * Mc[k]
    return [row[n:] for row in M]


def kernel_ridge(Xs, ys, lam):
    """Ridge in dual form. Returns (predict fn, closed-form LOO RMSE)."""
    n, m = len(Xs), len(Xs[0])
    ybar = sum(ys) / n
    xbar = [sum(x[j] for x in Xs) / n for j in range(m)]
    Xc = [[x[j] - xbar[j] for j in range(m)] for x in Xs]
    yc = [y - ybar for y in ys]
    K = [[sum(a * b for a, b in zip(Xc[i], Xc[j])) for j in range(n)] for i in range(n)]
    A = [[K[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
    Ainv = inverse(A)
    alpha = [sum(Ainv[i][j] * yc[j] for j in range(n)) for i in range(n)]
    w = [sum(alpha[i] * Xc[i][j] for i in range(n)) for j in range(m)]
    err = 0.0
    for i in range(n):
        fit = sum(K[i][j] * alpha[j] for j in range(n))
        h = sum(K[i][j] * Ainv[j][i] for j in range(n)) + 1.0 / n
        res = (yc[i] - fit) / max(1.0 - h, 1e-6)
        err += res * res
    loo = math.sqrt(err / n)
    return (lambda x: ybar + sum(wj * (xj - xb) for wj, xj, xb in zip(w, x, xbar))), loo


def fit_best(Z, ids, ys, feature_sets, lams, tag):
    best = None
    for fname, cols in feature_sets.items():
        Xs = [[Z[i][j] for j in cols] for i in ids]
        for lam in lams:
            f, r = kernel_ridge(Xs, ys, lam)
            if best is None or r < best[0]:
                best = (r, fname, lam, f, cols)
    r, fname, lam, f, cols = best
    print(f"  {tag}: chosen {fname}, lambda={lam}, LOO RMSE={r:.3f}")
    return lambda z: f([z[j] for j in cols])


def main():
    header, rows = read(DATA)
    names = [h for h in header if h not in GOALS]
    hidx = {h: k for k, h in enumerate(header)}
    R = [row_values(hidx, r, names) for r in rows]
    means = []
    for j in range(len(names)):
        vals = [x[j] for x in R if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    for x in R:
        for j, v in enumerate(x):
            if v is None:
                x[j] = means[j]
    n = len(R)

    E = [engineer(names, x) for x in R]
    full = [e + x for e, x in zip(E, R)]
    m = len(full[0])
    mu = [sum(r[j] for r in full) / n for j in range(m)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in full) / n) or 1.0 for j in range(m)]
    Z = [[(v - a) / s for v, a, s in zip(r, mu, sd)] for r in full]
    ne = len(E[0])

    # Label selection: stratified on best-position rating, diverse within slices.
    order = sorted(range(n), key=lambda i: E[i][0])
    chosen = []

    def dist(a, b):
        return sum((Z[a][j] - Z[b][j]) ** 2 for j in range(ne))

    step = n / BUDGET
    for k in range(BUDGET):
        lo, hi = int(k * step), max(int((k + 1) * step), int(k * step) + 1)
        bin_ = order[lo:hi]
        if not bin_:
            continue
        if not chosen:
            pick = bin_[len(bin_) // 2]
        else:
            pick = max(bin_, key=lambda i: min(dist(i, c) for c in chosen))
        chosen.append(pick)

    labels = {}
    for i in chosen:
        if i in labels:
            continue
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)
    print(f"Labelled {spent()} pool players (budget {BUDGET})")

    ids = list(labels)
    feature_sets = {
        "best-position": [0],
        "position ratings": list(range(ne)),
        "all stats": list(range(m)),
    }
    lams = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    print("Model selection:")
    f_ovr = fit_best(Z, ids, [labels[i][0] for i in ids], feature_sets, lams, "OVR+")
    f_age = fit_best(Z, ids, [labels[i][1] for i in ids], feature_sets, lams, "Age-")

    # Reference distribution from the pool (fixed before the stream starts).
    po = [f_ovr(z) for z in Z]
    pa = [f_age(z) for z in Z]
    mo = sum(po) / n
    so = math.sqrt(sum((v - mo) ** 2 for v in po) / n) or 1.0
    ma = sum(pa) / n
    sa = math.sqrt(sum((v - ma) ** 2 for v in pa) / n) or 1.0
    pool_sc = sorted((o - mo) / so - (a - ma) / sa for o, a in zip(po, pa))
    thr = pool_sc[min(n - 1, int((1 - TOP_SHARE) * n))]
    ovr_med = sorted(po)[n // 2]
    print(f"Flag rule: score >= {thr:.2f} (pool top {TOP_SHARE:.0%}) "
          f"and predicted OVR >= {ovr_med:.1f} (pool median)")

    # Stream: decide on each report as it arrives.
    flagged = []
    print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>6}  decision")
    with open(STREAM, newline="") as f:
        rd = csv.reader(f)
        sh = [h.strip() for h in next(rd)]
        sidx = {h: k for k, h in enumerate(sh)}
        row_no = 0
        for r in rd:
            if not r:
                continue
            x = row_values(sidx, r, names)
            x = [means[j] if v is None else v for j, v in enumerate(x)]
            z = [(v - a) / s for v, a, s in zip(engineer(names, x) + x, mu, sd)]
            o, a = f_ovr(z), f_age(z)
            sc = (o - mo) / so - (a - ma) / sa
            flag = sc >= thr and o >= ovr_med
            if flag:
                flagged.append(row_no)
            print(f"{row_no:>4} {o:>8.1f} {a:>8.1f} {sc:>6.2f}  "
                  f"{'CLOSER LOOK' if flag else 'pass'}")
            row_no += 1

    print(f"\nFlagged {len(flagged)} of {row_no} reports. Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
