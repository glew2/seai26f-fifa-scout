"""Step 1: find unusually good young players.

Approach:
  1. Use the free columns to build a cheap prior score for each player:
     a rough rating proxy plus a youth proxy (pace and stamina).
  2. Spend the 50-label budget in rounds:
     - Seed round: the strongest prior candidates plus a few diverse players.
     - Later rounds: fit ridge regressions for OVR+ and Age- on the labelled
       players, predict for everyone, and label the most promising
       unlabelled players.
  3. Rank only the labelled players, by their true values:
     score = z(OVR) - z(Age).
     This rewards high overall rating and young age.
"""
import csv
import json
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
ROUND_N = 10


def load():
    with open(PATH, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = []
        for line in r:
            rows.append([None if v.strip() == "?" else float(v) for v in line])
    return header, rows


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5 or 1.0


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12) for i in range(n)]


def ridge_fit(X, y, lam):
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for xi, yi in zip(X, y):
        for i in range(d):
            b[i] += xi[i] * yi
            for j in range(d):
                A[i][j] += xi[i] * xi[j]
    for i in range(1, d):  # do not penalise the intercept
        A[i][i] += lam
    return solve(A, b)


def predict(w, x):
    return sum(a * b for a, b in zip(w, x))


def main():
    header, rows = load()
    col = {h: i for i, h in enumerate(header)}
    n = len(rows)

    face = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
    gk = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]

    # Prior proxies built from the free columns only.
    def rating_proxy(r):
        fs = sorted((r[col[c]] for c in face), reverse=True)
        outfield = mean(fs[:4])
        keeper = mean([r[col[c]] for c in gk])
        return max(outfield, keeper) * 0.7 + r[col["Reactions"]] * 0.3

    def youth_proxy(r):
        return mean([r[col["Acceleration"]], r[col["Sprint Speed"]],
                     r[col["Stamina"]], r[col["Agility"]]])

    rp = [rating_proxy(r) for r in rows]
    yp = [youth_proxy(r) for r in rows]
    mr, sr, my, sy = mean(rp), std(rp), mean(yp), std(yp)
    prior = [(rp[i] - mr) / sr + 0.5 * (yp[i] - my) / sy for i in range(n)]

    # Standardised feature matrix for the regressions.
    feat_names = face + ["Reactions", "Composure", "Acceleration", "Sprint Speed",
                         "Stamina", "Agility", "Balance", "Strength", "Vision",
                         "Ball Control", "Weak foot", "Skill moves"]
    raw = [[r[col[c]] for c in feat_names] for r in rows]
    gkm = [mean([r[col[c]] for c in gk]) for r in rows]
    for i in range(n):
        raw[i] += [gkm[i], rp[i], max(rp[i] - 60, 0)]
    d = len(raw[0])
    mus = [mean([raw[i][j] for i in range(n)]) for j in range(d)]
    sds = [std([raw[i][j] for i in range(n)]) for j in range(d)]
    X = [[1.0] + [(raw[i][j] - mus[j]) / sds[j] for j in range(d)] for i in range(n)]

    labels = {}

    def buy(i):
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            labels[i] = label(i)
            return True
        except BudgetSpent:
            return False

    # Seed round: strongest prior candidates plus a few diverse players.
    order = sorted(range(n), key=lambda i: -prior[i])
    seed = order[:14]
    rng = random.Random(7)
    rest = order[14:]
    seed += rng.sample(rest, SEED_N - len(seed))
    for i in seed:
        buy(i)
    print(f"Seed round: labelled {len(labels)} players")

    # Active rounds: refit the models, then buy the best predicted players.
    pred_score = prior[:]
    while spent() < BUDGET:
        L = list(labels)
        Xl = [X[i] for i in L]
        w_ovr = ridge_fit(Xl, [labels[i]["OVR+"] for i in L], lam=3.0)
        w_age = ridge_fit(Xl, [labels[i]["Age-"] for i in L], lam=3.0)
        po = [predict(w_ovr, X[i]) for i in range(n)]
        pa = [predict(w_age, X[i]) for i in range(n)]
        mo, so, ma, sa = mean(po), std(po), mean(pa), std(pa)
        pred_score = [(po[i] - mo) / so - (pa[i] - ma) / sa for i in range(n)]
        cand = sorted((i for i in range(n) if i not in labels),
                      key=lambda i: -pred_score[i])
        k = min(ROUND_N, BUDGET - spent())
        got = 0
        for i in cand[:k]:
            if buy(i):
                got += 1
        print(f"Active round: labelled {got} more (total {spent()})")
        if got == 0:
            break

    # Final ranking uses the true labels only.
    L = list(labels)
    ovr = [labels[i]["OVR+"] for i in L]
    age = [labels[i]["Age-"] for i in L]
    mo, so, ma, sa = mean(ovr), std(ovr), mean(age), std(age)
    final = {i: (labels[i]["OVR+"] - mo) / so - (labels[i]["Age-"] - ma) / sa
             for i in L}
    ranked = sorted(L, key=lambda i: -final[i])
    picks = ranked[:10]

    print()
    print("Unusually good young players (labelled, best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'Age':>5} {'score':>7}")
    for k, i in enumerate(picks, 1):
        print(f"{k:>4} {i:>5} {labels[i]['OVR+']:>5.0f} "
              f"{labels[i]['Age-']:>5.0f} {final[i]:>7.2f}")
    print(f"Labels used: {spent()}/{BUDGET}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
