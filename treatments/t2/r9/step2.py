"""Step 2: guess a player's overall rating (OVR+) from his free stats."""
import json
import os
import statistics

from step1 import load, ovr_proxy, buy, BUDGET, GK

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
EXTRA = ["Reactions", "Composure", "Ball Control", "Short Passing"]


def feats(r):
    keeper = statistics.mean(r[c] for c in GK)
    return [ovr_proxy(r), keeper] + [r[c] for c in EXTRA]


def spread(rows, budget=BUDGET):
    """Label players evenly spread over the OVR proxy range, so the fit covers all levels."""
    order = sorted(range(len(rows)), key=lambda i: ovr_proxy(rows[i]))
    step = (len(order) - 1) / (budget - 1)
    return sorted({order[round(k * step)] for k in range(budget)})


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit(X, y, lam=1.0):
    """Ridge regression on standardized features (intercept not penalized)."""
    cols = list(zip(*X))
    mu = [statistics.mean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1 for c in cols]
    Z = [[(v - m) / s for v, m, s in zip(x, mu, sd)] for x in X]
    ym = statistics.mean(y)
    k = len(mu)
    A = [[sum(z[i] * z[j] for z in Z) + (lam if i == j else 0) for j in range(k)]
         for i in range(k)]
    b = [sum(z[i] * (t - ym) for z, t in zip(Z, y)) for i in range(k)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * (v - m) / s for wi, v, m, s in zip(w, x, mu, sd))


def main():
    rows = load()
    labels = buy(spread(rows))
    ids = list(labels)
    X = [feats(rows[i]) for i in ids]
    y = [labels[i]["OVR+"] for i in ids]
    model = fit(X, y)
    mae = statistics.mean(abs(model(x) - t) for x, t in zip(X, y))
    print(f"Labelled {len(ids)} players; training MAE {mae:.2f} OVR points.")

    new = load(GUESS)
    guesses = [round(model(feats(r)), 2) for r in new]
    print(f"Guessed OVR for {len(guesses)} new players. First 10:")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {g:>7.2f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
