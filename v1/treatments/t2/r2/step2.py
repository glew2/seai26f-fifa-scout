"""Step 2: guess a player's overall rating (OVR+) from his other stats.

Fits a ridge linear regression (standard library only) on fifa1000.csv,
using every column except OVR+ as a feature, then predicts OVR+ for each
player in guess_reports.csv. It also reports holdout accuracy on known data.
"""
import csv
import json
import statistics

from step1 import load, DATA

GUESS = "../../../data/guess_reports.csv"
TARGET = "OVR+"


def load_guess(path=GUESS):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items() if k != TARGET}
                for r in csv.DictReader(f)]


def solve(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(c + 1, n):
            f = M[r][c] / piv
            if f:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / (M[r][r] or 1e-12)
    return x


def fit(rows, feats, lam=1.0):
    """Ridge regression on standardized features; returns a predict function."""
    mu = {f: statistics.mean(r[f] for r in rows) for f in feats}
    sd = {f: statistics.pstdev([r[f] for r in rows]) or 1.0 for f in feats}

    def vec(r):
        return [1.0] + [(r[f] - mu[f]) / sd[f] for f in feats]

    X = [vec(r) for r in rows]
    y = [r[TARGET] for r in rows]
    n = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) for j in range(n)] for i in range(n)]
    for i in range(1, n):
        A[i][i] += lam
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(n)]
    w = solve(A, b)
    return lambda r: sum(wi * xi for wi, xi in zip(w, vec(r)))


def main():
    rows = load(DATA)
    feats = [k for k in rows[0] if k != TARGET]

    # Holdout check: train on first 800, test on last 200.
    predict = fit(rows[:800], feats)
    test = rows[800:]
    mae = statistics.mean(abs(predict(r) - r[TARGET]) for r in test)
    print(f"Holdout check (train 800 / test 200): mean absolute error = {mae:.2f} OVR points")

    # Final model on all known players.
    predict = fit(rows, feats)
    new = load_guess()
    guesses = [round(min(99.0, max(1.0, predict(r))), 1) for r in new]

    print(f"Guessed OVR+ for {len(guesses)} new players (first 10 shown):")
    print(f"{'row':>5} {'age':>4} {'guess':>6}")
    for i, (r, g) in enumerate(zip(new, guesses)):
        if i < 10:
            print(f"{i:>5} {int(r['Age-']):>4} {g:>6.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
