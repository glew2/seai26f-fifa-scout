"""step2.py - "Guess a player's overall rating from his stats".

Labels up to 50 players from scout1000.csv with the label oracle,
then fits a kernel ridge model on the free columns to predict OVR+.
The model's kernel and penalty are chosen by leave-one-out error.
It then predicts OVR+ for every row of guess_reports.csv.

How players are chosen for labelling:
1. 15 players spread across a quality heuristic, so the full rating range is covered.
2. The rest by farthest-first traversal in the standardised feature space,
   so the training set covers the space the guess players live in.
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
STRAT_N = 15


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


def matrix(header, rows, feats):
    idx = {h: i for i, h in enumerate(header)}
    X = []
    for row in rows:
        X.append([to_float(row[idx[h]]) if h in idx and idx[h] < len(row) else None
                  for h in feats])
    return X


def impute(Xs, d):
    for j in range(d):
        vals = [x[j] for X in Xs for x in X if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for X in Xs:
            for x in X:
                if x[j] is None:
                    x[j] = m


def engineer(feats, x):
    fi = {h: i for i, h in enumerate(feats)}
    main = sorted(x[fi[h]] for h in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if h in fi)
    gk = [x[fi[h]] for h in feats if h.startswith("GK")]
    top4 = sum(main[-4:]) / max(1, len(main[-4:])) if main else 0.0
    top3 = sum(main[-3:]) / max(1, len(main[-3:])) if main else 0.0
    gkm = sum(gk) / len(gk) if gk else 0.0
    return x + [top4, top3, gkm, max(top4, gkm)]


def standardize(all_rows):
    n, d = len(all_rows), len(all_rows[0])
    mu = [sum(x[j] for x in all_rows) / n for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in all_rows) / n) or 1.0 for j in range(d)]
    return lambda x: [(x[j] - mu[j]) / sd[j] for j in range(d)]


def invert(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            piv = 1e-12
        inv = 1.0 / piv
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c:
                f = M[r][c]
                if f:
                    Mr, Mc = M[r], M[c]
                    for k in range(2 * n):
                        Mr[k] -= f * Mc[k]
    return [row[n:] for row in M]


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def sqdist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def make_kernel(kind, g):
    if kind == "lin":
        return lambda a, b: dot(a, b) + 1.0
    if kind == "rbf":
        return lambda a, b: math.exp(-g * sqdist(a, b))
    # linear + rbf mix
    return lambda a, b: dot(a, b) + 1.0 + 25.0 * math.exp(-g * sqdist(a, b))


def fit_krr(Z, y, kern, lam):
    n = len(Z)
    ym = sum(y) / n
    yc = [t - ym for t in y]
    K = [[kern(Z[i], Z[j]) + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
    Kinv = invert(K)
    alpha = [dot(Kinv[i], yc) for i in range(n)]
    loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(n)) / n
    return alpha, ym, loo


def main():
    header, rows = read(DATA)
    gheader, grows = read(GUESS)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header if h not in goals]
    X = matrix(header, rows, feats)
    G = matrix(gheader, grows, feats)
    impute([X, G], len(feats))
    X = [engineer(feats, x) for x in X]
    G = [engineer(feats, x) for x in G]
    std = standardize(X + G)
    Z = [std(x) for x in X]
    ZG = [std(x) for x in G]
    n = len(Z)

    labels = {}

    def buy(i):
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o = to_float(lab.get("OVR+"))
        if o is not None:
            labels[i] = o
        return True

    # 1. stratified by heuristic (last engineered feature)
    hcol = len(X[0]) - 1
    order = sorted(range(n), key=lambda i: X[i][hcol])
    chosen = []
    for k in range(STRAT_N):
        i = order[int(round(k * (n - 1) / (STRAT_N - 1)))]
        if i not in chosen:
            chosen.append(i)
    # 2. farthest-first traversal
    mind = [min(sqdist(Z[i], Z[c]) for c in chosen) for i in range(n)]
    while len(chosen) < BUDGET:
        i = max(range(n), key=lambda t: mind[t])
        if mind[i] <= 0:
            break
        chosen.append(i)
        for t in range(n):
            d = sqdist(Z[t], Z[i])
            if d < mind[t]:
                mind[t] = d
    for i in chosen:
        if not buy(i):
            break

    ids = list(labels)
    Zt = [Z[i] for i in ids]
    yt = [labels[i] for i in ids]
    d = len(Zt[0])

    # model selection by leave-one-out
    best = None
    for kind in ("lin", "rbf", "mix"):
        gammas = [None] if kind == "lin" else [0.1 / d, 0.3 / d, 1.0 / d, 3.0 / d]
        for g in gammas:
            kern = make_kernel(kind, g)
            for lam in (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
                alpha, ym, loo = fit_krr(Zt, yt, kern, lam)
                if best is None or loo < best[0]:
                    best = (loo, kind, g, lam, alpha, ym, kern)
    loo, kind, g, lam, alpha, ym, kern = best

    lo, hi = min(yt), max(yt)
    span = hi - lo
    guesses = []
    for z in ZG:
        p = ym + sum(a * kern(zt, z) for a, zt in zip(alpha, Zt))
        p = max(lo - 0.25 * span, min(hi + 0.25 * span, p))
        guesses.append(round(p, 2))

    print(f"Labelled {spent()} players (budget {BUDGET}); OVR range {lo:.0f}-{hi:.0f}.")
    print(f"Model: kernel={kind} gamma={g} lambda={lam}  LOO RMSE={math.sqrt(loo):.2f}")
    print("First 10 guesses (row: OVR):")
    for r, v in enumerate(guesses[:10]):
        print(f"  {r:>3}: {v:6.2f}")
    sys.stdout.flush()
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
