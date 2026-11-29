"""step1.py - Find unusually good young players.

Labels at most 50 players with the oracle, chosen in rounds using only the free
columns, then ranks the labelled players.

Selection works in rounds:
  1. Seed: label 20 players spread across a free "quality proxy".
  2. Fit ridge regressions that predict OVR+ and Age- from the free columns.
  3. Label the next batch with the best predicted score (high OVR, low age).
     Repeat until the budget is used.

Final ranking uses the true labels: Pareto front first (high OVR, low Age),
then a balanced score, z(OVR) - z(Age).
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
BATCH = 10
GOALS = ("OVR+", "Age-")


def load():
    with open(DATA, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    free = [i for i, h in enumerate(header) if h not in GOALS]
    names = [header[i] for i in free]
    X = []
    for r in rows:
        v = []
        for i in free:
            try:
                v.append(float(r[i]))
            except (ValueError, IndexError):
                v.append(None)
        X.append(v)
    # Fill missing values with the column mean, then standardise each column.
    m = len(names)
    for j in range(m):
        vals = [x[j] for x in X if x[j] is not None]
        mu = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = mu
    raw = [list(x) for x in X]
    for j in range(m):
        col = [x[j] for x in X]
        mu = sum(col) / len(col)
        sd = math.sqrt(sum((c - mu) ** 2 for c in col) / len(col)) or 1.0
        for x in X:
            x[j] = (x[j] - mu) / sd
    return names, raw, X


def proxy(names, raw_row):
    idx = {n: k for k, n in enumerate(names)}
    main = [raw_row[idx[c]] for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if c in idx]
    gk = [raw_row[idx[c]] for c in names if c.startswith("GK ")]
    a = sum(main) / len(main) if main else 0.0
    b = sum(gk) / len(gk) if gk else 0.0
    return max(a, b)


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c] / piv
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] or 1e-12) for i in range(n)]


def ridge(Xs, ys, lam=3.0):
    m = len(Xs[0])
    ybar = sum(ys) / len(ys)
    xbar = [sum(x[j] for x in Xs) / len(Xs) for j in range(m)]
    Xc = [[x[j] - xbar[j] for j in range(m)] for x in Xs]
    yc = [y - ybar for y in ys]
    A = [[sum(r[i] * r[j] for r in Xc) + (lam if i == j else 0.0) for j in range(m)] for i in range(m)]
    b = [sum(r[i] * y for r, y in zip(Xc, yc)) for i in range(m)]
    w = solve(A, b)
    return lambda x: ybar + sum(wj * (xj - xb) for wj, xj, xb in zip(w, x, xbar))


def zs(vals):
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
    return [(v - mu) / sd for v in vals]


def main():
    random.seed(1)
    names, raw, X = load()
    n = len(X)
    labels = {}

    def buy(i):
        if i in labels:
            return True
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(lab["OVR+"]), float(lab["Age-"]))
        return True

    # Round 1: stratified seed across the quality proxy, tilted to the top.
    order = sorted(range(n), key=lambda i: -proxy(names, raw[i]))
    top = order[: n // 2]
    step = len(top) / SEED_N
    for k in range(SEED_N):
        lo, hi = int(k * step), max(int((k + 1) * step), int(k * step) + 1)
        buy(random.choice(top[lo:hi]))
    print(f"Seed labelled: {spent()} players")

    # Later rounds: model-guided picks.
    while spent() < BUDGET:
        ids = list(labels)
        Xs = [X[i] for i in ids]
        f_ovr = ridge(Xs, [labels[i][0] for i in ids])
        f_age = ridge(Xs, [labels[i][1] for i in ids])
        cand = [i for i in range(n) if i not in labels]
        po = zs([f_ovr(X[i]) for i in cand])
        pa = zs([f_age(X[i]) for i in cand])
        score = {i: po[k] - 0.8 * pa[k] for k, i in enumerate(cand)}
        cand.sort(key=lambda i: -score[i])
        take = min(BATCH, BUDGET - spent())
        got = 0
        for i in cand:
            if got >= take:
                break
            if not buy(i):
                break
            got += 1
        if got == 0:
            break
        print(f"Model round done: {spent()} players labelled")

    # Final ranking on true labels.
    ids = list(labels)
    ov = zs([labels[i][0] for i in ids])
    ag = zs([labels[i][1] for i in ids])
    sc = {i: ov[k] - ag[k] for k, i in enumerate(ids)}
    front = {}
    remaining = set(ids)
    level = 0
    while remaining:
        nd = [i for i in remaining if not any(
            labels[j][0] >= labels[i][0] and labels[j][1] <= labels[i][1]
            and labels[j] != labels[i] for j in remaining)]
        for i in nd:
            front[i] = level
        remaining -= set(nd)
        level += 1
    ranked = sorted(ids, key=lambda i: (front[i], -sc[i]))
    picks = ranked[:10]

    print("\nUnusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'front':>5} {'score':>6}")
    for r, i in enumerate(picks, 1):
        o, a = labels[i]
        print(f"{r:>4} {i:>5} {o:>6.1f} {a:>5.1f} {front[i]:>5} {sc[i]:>6.2f}")
    print(f"\nLabels used: {spent()} / {BUDGET}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
