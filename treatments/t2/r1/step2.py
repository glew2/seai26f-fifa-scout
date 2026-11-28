"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Reuses step1's loader and proxy. We label 50 players spread evenly across
the proxy range (so the fit sees weak and strong players), fit a small
ridge-regularised linear model, and apply it to guess_reports.csv.
"""
import json
import os

from oracle import label, spent, BudgetSpent
from step1 import load, proxy, MAIN, GK, BUDGET

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def features(r):
    field = sorted(r[c] for c in MAIN)[-4:]
    gk = sum(r[c] for c in GK) / len(GK)
    return [1.0, sum(field) / 4, gk, max(sum(field) / 4, gk),
            r["Reactions"], r["Composure"], r["Ball Control"], proxy(r)]


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda k: abs(M[k][c]))
        M[c], M[p] = M[p], M[c]
        for k in range(n):
            if k != c and M[c][c]:
                f = M[k][c] / M[c][c]
                M[k] = [x - f * y for x, y in zip(M[k], M[c])]
    return [M[i][n] / M[i][i] if M[i][i] else 0.0 for i in range(n)]


def fit(X, y, lam=1.0):
    d = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i else 0.0)
          for j in range(d)] for i in range(d)]
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(d)]
    return solve(A, b)


def spread_labels(rows, budget=BUDGET):
    order = sorted(range(len(rows)), key=lambda i: proxy(rows[i]))
    step = (len(order) - 1) / max(budget - 1, 1)
    picks = sorted({order[round(k * step)] for k in range(budget)})
    out = {}
    for i in picks:
        try:
            out[i] = label(i)["OVR+"]
        except BudgetSpent:
            break
    return out


def main():
    rows = load()
    labelled = spread_labels(rows)
    X = [features(rows[i]) for i in labelled]
    y = list(labelled.values())
    w = fit(X, y)
    pred = lambda r: sum(a * b for a, b in zip(w, features(r)))
    mae = sum(abs(pred(rows[i]) - t) for i, t in labelled.items()) / len(y)
    new = load(GUESS)
    guesses = [round(pred(r), 2) for r in new]
    print(f"Labelled {spent()} players; training MAE {mae:.2f}")
    print(f"{'row':>4} {'guess OVR':>10}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>4} {g:>10.2f}")
    print(f"... ({len(guesses)} guesses total)")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
