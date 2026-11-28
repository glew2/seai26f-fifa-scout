"""Step 2: guess a player's overall rating (OVR+) from his other stats.

Approach: ridge-regularised linear regression of OVR+ on all other columns
(standardised), solved with plain Gaussian elimination. Trained on
fifa1000.csv, checked on a hold-out split, then applied to guess_reports.csv.
"""
import csv
import json
import os

from step1 import load, OVR

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def load_reports(path=GUESS):
    """Like step1.load, but the unknown OVR+ ('?') is left out."""
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items() if k != OVR} for r in csv.DictReader(f)]


def solve(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [row[:] + [bi] for row, bi in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(c + 1, n):
            f = M[r][c] / piv
            if f:
                for j in range(c, n + 1):
                    M[r][j] -= f * M[c][j]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][j] * x[j] for j in range(r + 1, n))) / (M[r][r] or 1e-12)
    return x


def fit_ridge(rows, feats, lam=1.0):
    """Return a predict(row) function trained on rows (target OVR+)."""
    n = len(rows)
    mu = [sum(r[f] for r in rows) / n for f in feats]
    sd = [(sum((r[f] - m) ** 2 for r in rows) / n) ** 0.5 or 1.0 for f, m in zip(feats, mu)]
    X = [[(r[f] - m) / s for f, m, s in zip(feats, mu, sd)] for r in rows]
    ym = sum(r[OVR] for r in rows) / n
    y = [r[OVR] - ym for r in rows]
    d = len(feats)
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    b = [sum(x[i] * yi for x, yi in zip(X, y)) for i in range(d)]
    w = solve(A, b)
    lo, hi = min(r[OVR] for r in rows), max(r[OVR] for r in rows)

    def predict(r):
        v = ym + sum(wi * (r[f] - m) / s for wi, f, m, s in zip(w, feats, mu, sd))
        return min(hi, max(lo, v))
    return predict


if __name__ == "__main__":
    rows = load()
    feats = [k for k in rows[0] if k != OVR]

    # Hold-out check: train on 80%, test on 20%.
    cut = int(len(rows) * 0.8)
    pred = fit_ridge(rows[:cut], feats)
    test = rows[cut:]
    mae = sum(abs(pred(r) - r[OVR]) for r in test) / len(test)
    print(f"Loaded {len(rows)} players, {len(feats)} stat columns.")
    print(f"Hold-out check ({len(test)} players): mean absolute error = {mae:.2f} OVR points")

    # Final model on all data, guess the new reports.
    pred = fit_ridge(rows, feats)
    reports = load_reports()
    guesses = [round(pred(r), 1) for r in reports]
    print(f"Guessed OVR+ for {len(reports)} new players (first 10 shown):")
    print(f"{'row':>5} {'age':>4} {'guess':>6}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {int(reports[i]['Age-']):>4} {g:>6.1f}")
    print(json.dumps({"guesses": guesses}))
