"""step1.py - "Find me unusually good young players".

Uses free attribute columns to choose whom to label, spending at most 50 labels.
1. Seed: label 20 players spread across a free-column quality heuristic.
2. Fit ridge regressions (standard library only) for OVR+ and Age-.
3. Three rounds of 10: label the unlabelled players with the best predicted
   "good and young" score, then refit.
4. Rank the labelled players by Pareto rank (maximise OVR, minimise Age),
   breaking ties with z(OVR) - z(Age).
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
ROUND_N = 10


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load():
    with open(DATA, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header if h not in goals]
    idx = {h: i for i, h in enumerate(header)}
    X = []
    for row in rows:
        X.append([to_float(row[idx[h]]) if idx[h] < len(row) else None for h in feats])
    # mean-impute missing values
    for j in range(len(feats)):
        vals = [x[j] for x in X if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = m
    return feats, X


def heuristic(feats, x):
    fi = {h: i for i, h in enumerate(feats)}
    main = [x[fi[h]] for h in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if h in fi]
    gk = [x[fi[h]] for h in feats if h.startswith("GK")]
    out = sum(sorted(main)[-4:]) / 4 if len(main) >= 4 else 0
    g = sum(gk) / len(gk) if gk else 0
    return max(out, g)


def standardize(X):
    n, d = len(X), len(X[0])
    mu = [sum(x[j] for x in X) / n for j in range(d)]
    sd = []
    for j in range(d):
        v = sum((x[j] - mu[j]) ** 2 for x in X) / n
        sd.append(math.sqrt(v) or 1.0)
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(d)] for x in X]
    return Z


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


def ridge_fit(Z, y, lam):
    d = len(Z[0])
    ym = sum(y) / len(y)
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for z, t in zip(Z, y):
        tc = t - ym
        for i in range(d):
            zi = z[i]
            b[i] += zi * tc
            Ai = A[i]
            for j in range(d):
                Ai[j] += zi * z[j]
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    return w, ym


def predict(w, b0, z):
    return b0 + sum(a * c for a, c in zip(w, z))


def mean_sd(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) or 1.0
    return m, s


def main():
    feats, X = load()
    n = len(X)
    Z = standardize(X)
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
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)
        return True

    # 1. seed: spread over heuristic quantiles (slightly biased to top)
    h = [heuristic(feats, x) for x in X]
    order = sorted(range(n), key=lambda i: -h[i])
    for k in range(SEED_N):
        q = (k / (SEED_N - 1)) ** 1.5  # denser near the top
        buy(order[min(n - 1, int(q * (n - 1)))])

    # 2-3. active rounds
    while spent() < BUDGET:
        ids = list(labels)
        lam = max(1.0, 40.0 / max(1, len(ids)) * 5)
        wo, bo = ridge_fit([Z[i] for i in ids], [labels[i][0] for i in ids], lam)
        wa, ba = ridge_fit([Z[i] for i in ids], [labels[i][1] for i in ids], lam)
        mo, so = mean_sd([labels[i][0] for i in ids])
        ma, sa = mean_sd([labels[i][1] for i in ids])
        cand = []
        for i in range(n):
            if i in labels:
                continue
            po = predict(wo, bo, Z[i])
            pa = predict(wa, ba, Z[i])
            cand.append(((po - mo) / so - (pa - ma) / sa, i))
        cand.sort(reverse=True)
        k = min(ROUND_N, BUDGET - spent())
        bought = 0
        for _, i in cand:
            if bought >= k:
                break
            if not buy(i):
                break
            bought += 1
        if bought == 0:
            break

    # 4. final ranking among labelled
    ids = list(labels)
    mo, so = mean_sd([labels[i][0] for i in ids])
    ma, sa = mean_sd([labels[i][1] for i in ids])
    score = {i: (labels[i][0] - mo) / so - (labels[i][1] - ma) / sa for i in ids}
    rank = {}
    remaining = set(ids)
    r = 0
    while remaining:
        front = [i for i in remaining if not any(
            labels[j][0] >= labels[i][0] and labels[j][1] <= labels[i][1]
            and labels[j] != labels[i] for j in remaining)]
        for i in front:
            rank[i] = r
        remaining -= set(front)
        r += 1
    final = sorted(ids, key=lambda i: (rank[i], -score[i]))
    picks = final[:10]

    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print(f"{'pos':>3} {'row':>5} {'OVR':>6} {'Age':>5} {'front':>5} {'score':>7}")
    for p, i in enumerate(picks, 1):
        o, a = labels[i]
        print(f"{p:>3} {i:>5} {o:>6.1f} {a:>5.1f} {rank[i]:>5} {score[i]:>7.2f}")
    sys.stdout.flush()
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
