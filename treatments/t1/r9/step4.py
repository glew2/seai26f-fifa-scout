"""step4.py - Flag streaming scouting reports worth a closer look, one at a time.

"Worth a closer look" follows step 1: a player who is unusually good for his age
(high OVR+, low Age-). The stream players cannot be labelled, so we learn both
goals from the 1,000-player pool and score each report as it arrives.

Approach (standard library only):
1. Read the free columns of scout1000.csv. Build features: standardized stats
   plus engineered ones (outfield face mean, GK mean, their max, GK flag,
   top-3 face mean). The standardization uses pool statistics only, so no
   future report leaks into an earlier decision.
2. Spend the 50 labels in two parts:
   - 20 strong players by a skill heuristic, spread out by farthest-point picks
     so the top end is well covered.
   - 30 farthest-point picks over the whole pool, so the models see all
     player types and ages.
3. Fit ridge models for OVR+ and Age-. The feature set and penalty for each are
   chosen by leave-one-out error. Large penalties are allowed so a weak age
   model shrinks toward the mean.
4. Score = z(pred OVR) - z(pred Age), with z taken from the pool predictions.
5. Stream: read the reports in file order. For each report, compare its score
   with the 90th percentile of scores from the pool plus the reports seen so far.
   Flag it if it is at or above that line and its predicted OVR is above the
   pool median. Each decision is made immediately and never revised.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

POOL_PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
N_STRONG = 20
STRONG_POOL = 150
FLAG_QUANTILE = 0.90
LAMBDAS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


# ---------------------------------------------------------------- utils
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        for k in range(c, n + 1):
            M[c][k] /= piv
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                Mr, Mc = M[r], M[c]
                for k in range(c, n + 1):
                    Mr[k] -= f * Mc[k]
    return [M[i][n] for i in range(n)]


def ridge_fit(X, y, lam):
    n, d = len(X), len(X[0])
    xm = [sum(r[j] for r in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[r[j] - xm[j] for j in range(d)] for r in X]
    yc = [v - ym for v in y]
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r, t in zip(Xc, yc):
        for i in range(d):
            ri = r[i]
            if ri == 0.0:
                continue
            Ai = A[i]
            for j in range(d):
                Ai[j] += ri * r[j]
            b[i] += ri * t
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    w0 = ym - sum(w[j] * xm[j] for j in range(d))
    return w0, w


def predict(model, x):
    w0, w = model
    return w0 + sum(a * b for a, b in zip(w, x))


def loo_rmse(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        m = ridge_fit(X[:k] + X[k + 1:], y[:k] + y[k + 1:], lam)
        err += (predict(m, X[k]) - y[k]) ** 2
    return math.sqrt(err / len(X))


def mean_sd(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / max(len(v) - 1, 1))
    return m, (s if s > 1e-9 else 1.0)


def quantile(v, q):
    s = sorted(v)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def farthest_points(Z, candidates, start, k):
    """Greedy farthest-point picks from candidates, given already chosen `start`."""
    chosen = list(start)
    dmin = {}
    for i in candidates:
        if i in chosen:
            continue
        dmin[i] = min((dist(Z[i], Z[c]) for c in chosen), default=float("inf"))
    picks = []
    while len(picks) < k and dmin:
        best = max(dmin, key=lambda i: dmin[i])
        picks.append(best)
        del dmin[best]
        for i in dmin:
            d = dist(Z[i], Z[best])
            if d < dmin[i]:
                dmin[i] = d
    return picks


# ---------------------------------------------------------------- main
def main():
    with open(POOL_PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        prow = [r for r in reader if r and any(c.strip() for c in r)]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    pidx = {h: k for k, h in enumerate(header)}
    d = len(free)
    col = {h: j for j, h in enumerate(free)}

    pool = [[to_float(r[pidx[h]]) if pidx[h] < len(r) else None for h in free]
            for r in prow]
    means = []
    for j in range(d):
        vals = [x[j] for x in pool if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    for x in pool:
        for j in range(d):
            if x[j] is None:
                x[j] = means[j]
    n = len(pool)
    print(f"Pool: {n} players, {d} free columns.")

    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gkc = [c for c in free if c.startswith("GK ")]

    def engineered(r):
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        top = sorted((r[col[c]] for c in face), reverse=True)[:3] if face else [0.0]
        return [out, gk, max(out, gk), 1.0 if gk > out else 0.0, sum(top) / len(top)]

    full = [r + engineered(r) for r in pool]
    D = len(full[0])
    mu, sd = [], []
    for j in range(D):
        m, s = mean_sd([r[j] for r in full])
        mu.append(m)
        sd.append(s)

    def zrow(r):
        return [(r[j] - mu[j]) / sd[j] for j in range(D)]

    Z = [zrow(r) for r in full]

    # ---- choose labels
    react = col.get("Reactions")
    prior = [0.7 * r[d + 2] + 0.3 * (r[react] if react is not None else r[d + 2])
             for r in full]
    order = sorted(range(n), key=lambda i: -prior[i])
    strong = farthest_points(Z, order[:STRONG_POOL], [order[0]], N_STRONG - 1)
    chosen = [order[0]] + strong
    chosen += farthest_points(Z, range(n), chosen, BUDGET - len(chosen))

    labelled = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labelled[i] = (o, a)
    print(f"Labels used: {spent()} / {BUDGET}")

    ids = list(labelled)
    yO = [labelled[i][0] for i in ids]
    yA = [labelled[i][1] for i in ids]

    eng_idx = list(range(d, D))
    key_names = face + ["Reactions", "Composure", "Ball Control",
                        "Acceleration", "Sprint Speed", "Stamina", "Strength", "Agility"]
    key_idx = sorted(set([col[c] for c in key_names if c in col] + eng_idx))
    sets = {"all": list(range(D)), "key": key_idx, "engineered": eng_idx}

    def choose(y, tag):
        best = None
        for name, cols in sets.items():
            X = [[Z[i][j] for j in cols] for i in ids]
            for lam in LAMBDAS:
                e = loo_rmse(X, y, lam)
                if best is None or e < best[0]:
                    best = (e, name, lam)
        e, name, lam = best
        cols = sets[name]
        model = ridge_fit([[Z[i][j] for j in cols] for i in ids], y, lam)
        _, ysd = mean_sd(y)
        print(f"{tag}: features={name}, lambda={lam}, LOO RMSE={e:.2f} "
              f"(label sd {ysd:.2f})")
        return cols, model

    colsO, mO = choose(yO, "OVR model")
    colsA, mA = choose(yA, "Age model")

    def predict_both(z):
        return (predict(mO, [z[j] for j in colsO]),
                predict(mA, [z[j] for j in colsA]))

    pool_preds = [predict_both(z) for z in Z]
    oM, oS = mean_sd([p[0] for p in pool_preds])
    aM, aS = mean_sd([p[1] for p in pool_preds])

    def score(p):
        return (p[0] - oM) / oS - (p[1] - aM) / aS

    history = [score(p) for p in pool_preds]
    ovr_floor = quantile([p[0] for p in pool_preds], 0.5)
    print(f"Initial flag line (pool {int(FLAG_QUANTILE * 100)}th pct score): "
          f"{quantile(history, FLAG_QUANTILE):.2f}; OVR floor {ovr_floor:.1f}")

    # ---- stream, one report at a time
    flagged = []
    print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>6} {'line':>6}  decision")
    with open(STREAM_PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        sh = [h.strip() for h in next(reader)]
        sidx = {h: k for k, h in enumerate(sh)}
        row = 0
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            raw = []
            for j, h in enumerate(free):
                v = to_float(r[sidx[h]]) if h in sidx and sidx[h] < len(r) else None
                raw.append(means[j] if v is None else v)
            z = zrow(raw + engineered(raw))
            p = predict_both(z)
            s = score(p)
            line = quantile(history, FLAG_QUANTILE)
            flag = s >= line and p[0] > ovr_floor
            if flag:
                flagged.append(row)
                print(f"{row:>4} {p[0]:>8.1f} {p[1]:>8.1f} {s:>6.2f} {line:>6.2f}  LOOK CLOSER")
            history.append(s)
            row += 1

    print(f"\nReports processed: {row}; flagged {len(flagged)} "
          f"({100.0 * len(flagged) / max(row, 1):.1f}%).")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
