"""Step 2: Guess a player's overall rating (OVR+) from his other stats.

Approach: ridge linear regression (standardized features, closed-form normal
equations solved by Gaussian elimination) learned on fifa1000.csv, then applied
to every row of guess_reports.csv. A quick holdout check reports accuracy.
"""
import csv
import json
import math
import os

from step1 import load_rows, DATA_PATH

GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
LAMBDA = 1.0


def load_guess_rows(path=GUESS_PATH):
    """Like step1.load_rows, but tolerates '?' in the target column."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): (None if v.strip() == "?" else float(v))
                 for k, v in r.items()} for r in csv.DictReader(f)]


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


def fit_ridge(rows, feats, lam=LAMBDA):
    """Return a predict(row) function from ridge regression on standardized features."""
    n = len(rows)
    mu = [sum(r[f] for r in rows) / n for f in feats]
    sd = [math.sqrt(sum((r[f] - m) ** 2 for r in rows) / n) or 1.0 for f, m in zip(feats, mu)]
    X = [[(r[f] - m) / s for f, m, s in zip(feats, mu, sd)] for r in rows]
    ym = sum(r[TARGET] for r in rows) / n
    y = [r[TARGET] - ym for r in rows]
    d = len(feats)
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    b = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(d)]
    w = solve(A, b)

    def predict(r):
        return ym + sum(wi * (r[f] - m) / s for wi, f, m, s in zip(w, feats, mu, sd))
    return predict


def main():
    rows = load_rows(DATA_PATH)
    feats = [k for k in rows[0] if k != TARGET]

    # Quick holdout check: train on 80%, test on 20%.
    cut = int(len(rows) * 0.8)
    pred = fit_ridge(rows[:cut], feats)
    errs = [pred(r) - r[TARGET] for r in rows[cut:]]
    mae = sum(abs(e) for e in errs) / len(errs)
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    print(f"Trained on {len(rows)} players with {len(feats)} stats.")
    print(f"Holdout check (last {len(errs)} rows): MAE = {mae:.2f}, RMSE = {rmse:.2f} OVR points")

    pred = fit_ridge(rows, feats)
    new = load_guess_rows()
    guesses = [round(pred(r), 2) for r in new]
    print(f"Guessed OVR for {len(new)} new players (first 10 shown):")
    print(f"{'row':>5} {'age':>4} {'guess':>7}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {int(new[i]['Age-']):>4} {g:>7.2f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
