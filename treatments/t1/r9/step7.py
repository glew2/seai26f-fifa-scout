"""step7.py - Show the best trade-offs between how good a player is (OVR+) and how young he is (Age-).

"Best trade-offs" = the Pareto front: players for whom no other player is both
at least as good AND at least as young (and strictly better on one of the two).

Approach (standard library only):
1. Read the free columns for all 1,000 players. Standardize them and add a few
   engineered features (outfield face mean, GK mean, their max, GK flag,
   top-3 face mean).
2. Seed labels (20): 10 strong players by a skill heuristic, spread out by
   farthest-point picks, and 10 farthest-point picks over the whole pool, so the
   age model sees variety.
3. Front-seeking active learning (30 more labels). Each round:
   - fit ridge models for OVR+ and Age-, and estimate their error by 5-fold CV;
   - give every unlabelled player an optimistic guess
     (OVR + k*err, Age - k*err), with k shrinking as the budget runs out;
   - measure how far that guess sits beyond the current labelled front
     (additive epsilon, in label-sd units);
   - label the player who would push the front out the most.
4. The answer is the Pareto front of the labelled players (true values only).
   Unlabelled players whose predictions look front-worthy are listed as
   "worth checking", but they are not in the answer.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SEED_STRONG = 10
N_SEED_SPREAD = 10
STRONG_POOL = 150
LAMBDAS = [3.0, 10.0, 30.0, 100.0]
random.seed(7)


# ---------------------------------------------------------------- utils
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean_sd(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / max(len(v) - 1, 1))
    return m, (s if s > 1e-9 else 1.0)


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


def cv_rmse(X, y, lam, k=5):
    n = len(X)
    perm = list(range(n))
    random.Random(len(X)).shuffle(perm)
    folds = [perm[f::k] for f in range(k)]
    err, cnt = 0.0, 0
    for f in folds:
        if not f:
            continue
        fs = set(f)
        tr = [i for i in range(n) if i not in fs]
        m = ridge_fit([X[i] for i in tr], [y[i] for i in tr], lam)
        for i in f:
            err += (predict(m, X[i]) - y[i]) ** 2
            cnt += 1
    return math.sqrt(err / max(cnt, 1))


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def farthest_points(Z, candidates, start, k):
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
            dd = dist(Z[i], Z[best])
            if dd < dmin[i]:
                dmin[i] = dd
    return picks


def dominates(p, q):
    """p, q = (ovr, age). Higher OVR and lower age are better."""
    return p[0] >= q[0] and p[1] <= q[1] and (p[0] > q[0] or p[1] < q[1])


def pareto(points):
    """points: dict id -> (ovr, age). Returns ids on the front."""
    ids = list(points)
    return [i for i in ids
            if not any(dominates(points[j], points[i]) for j in ids if j != i)]


# ---------------------------------------------------------------- main
def main():
    with open(PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    col = {h: j for j, h in enumerate(free)}
    d = len(free)
    raw = [[to_float(r[idx[h]]) if idx[h] < len(r) else None for h in free] for r in rows]
    for j in range(d):
        vals = [x[j] for x in raw if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in raw:
            if x[j] is None:
                x[j] = m
    n = len(raw)
    print(f"Loaded {n} players with {d} free columns.")

    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gkc = [c for c in free if c.startswith("GK ")]

    def engineered(r):
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        top = sorted((r[col[c]] for c in face), reverse=True)[:3] if face else [0.0]
        return [out, gk, max(out, gk), 1.0 if gk > out else 0.0, sum(top) / len(top)]

    full = [r + engineered(r) for r in raw]
    D = len(full[0])
    mu, sdv = [], []
    for j in range(D):
        m, s = mean_sd([r[j] for r in full])
        mu.append(m)
        sdv.append(s)
    Z = [[(r[j] - mu[j]) / sdv[j] for j in range(D)] for r in full]

    labelled = {}

    def buy(i):
        if i in labelled:
            return True
        if spent() >= BUDGET:
            return False
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labelled[i] = (o, a)
        return True

    # ---- seeds
    react = col.get("Reactions")
    prior = [0.7 * r[d + 2] + 0.3 * (r[react] if react is not None else r[d + 2])
             for r in full]
    order = sorted(range(n), key=lambda i: -prior[i])
    seeds = [order[0]]
    seeds += farthest_points(Z, order[:STRONG_POOL], seeds, N_SEED_STRONG - 1)
    seeds += farthest_points(Z, range(n), seeds, N_SEED_SPREAD)
    for i in seeds:
        if not buy(i):
            break
    print(f"Seeded with {len(labelled)} labels.")

    # ---- front-seeking active learning
    def fit_models():
        ids = list(labelled)
        X = [Z[i] for i in ids]
        out = []
        for t in (0, 1):
            y = [labelled[i][t] for i in ids]
            best = None
            for lam in LAMBDAS:
                e = cv_rmse(X, y, lam)
                if best is None or e < best[0]:
                    best = (e, lam)
            out.append((ridge_fit(X, y, best[1]), best[0], best[1]))
        return out

    seed_count = len(labelled)
    while spent() < BUDGET:
        (mO, eO, _), (mA, eA, _) = fit_models()
        ids = list(labelled)
        _, oS = mean_sd([labelled[i][0] for i in ids])
        _, aS = mean_sd([labelled[i][1] for i in ids])
        front = [labelled[i] for i in pareto(labelled)]
        frac_left = (BUDGET - spent()) / max(BUDGET - seed_count, 1)
        kappa = 0.3 + 0.9 * frac_left
        best, best_eps = None, -1e18
        for i in range(n):
            if i in labelled:
                continue
            o = predict(mO, Z[i]) + kappa * eO
            a = predict(mA, Z[i]) - kappa * eA
            # additive epsilon: >0 means the guess escapes every front point
            eps = min(max((o - fo) / oS, (fa - a) / aS) for fo, fa in front)
            if eps > best_eps:
                best, best_eps = i, eps
        if best is None or not buy(best):
            break
    print(f"Labels used: {spent()} / {BUDGET}")

    # ---- final models (for "worth checking" only)
    (mO, eO, lO), (mA, eA, lA) = fit_models()
    yO = [v[0] for v in labelled.values()]
    yA = [v[1] for v in labelled.values()]
    print(f"OVR model: lambda={lO}, CV RMSE={eO:.2f} (label sd {mean_sd(yO)[1]:.2f})")
    print(f"Age model: lambda={lA}, CV RMSE={eA:.2f} (label sd {mean_sd(yA)[1]:.2f})")

    front = sorted(pareto(labelled), key=lambda i: (labelled[i][1], -labelled[i][0]))

    print("\nBest trade-offs (Pareto front of labelled players, youngest first):")
    print("No other labelled player is both better and younger than these.")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for i in front:
        o, a = labelled[i]
        print(f"{i:>5} {o:>6.1f} {a:>5.1f}")

    # unlabelled players whose predictions would sit on/near the front
    fpts = [labelled[i] for i in front]
    _, oS = mean_sd(yO)
    _, aS = mean_sd(yA)
    maybe = []
    for i in range(n):
        if i in labelled:
            continue
        o, a = predict(mO, Z[i]), predict(mA, Z[i])
        eps = min(max((o - fo) / oS, (fa - a) / aS) for fo, fa in fpts)
        maybe.append((eps, i, o, a))
    maybe.sort(reverse=True)
    print("\nUnlabelled players worth checking (predicted, not in the answer):")
    print(f"{'row':>5} {'predOVR':>8} {'predAge':>8} {'margin':>7}")
    for eps, i, o, a in maybe[:5]:
        print(f"{i:>5} {o:>8.1f} {a:>8.1f} {eps:>7.2f}")

    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
