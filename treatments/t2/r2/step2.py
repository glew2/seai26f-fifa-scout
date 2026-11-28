"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Plan:
1. Load the 1,000 players with step1.load_rows and rank them by step1.proxy.
2. Buy labels for 50 players spread evenly across that ranking, so the model
   sees weak, average and strong players (not only the top 50 like step 1).
3. Fit a small ridge regression: OVR ~ proxy + face stats + Reactions + Composure.
4. Apply it to the 200 new players in guess_reports.csv.
"""
import json
import os

from oracle import label, spent, BudgetSpent
from step1 import load_rows, proxy, BUDGET, FACE

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
EXTRA = ["Reactions", "Composure"]


def features(row):
    return [1.0, proxy(row)] + [row.get(c, 0.0) for c in FACE + EXTRA]


def label_spread(rows, budget=BUDGET):
    """Label players evenly spaced along the proxy ranking."""
    order = sorted(range(len(rows)), key=lambda i: proxy(rows[i]))
    n = len(order)
    picks = sorted({order[round(k * (n - 1) / (budget - 1))] for k in range(budget)})
    labels = {}
    for i in picks:
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    return labels


def solve(a, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c and m[c][c]:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] if m[i][i] else 0.0 for i in range(n)]


def fit_ridge(X, y, lam=1.0):
    d = len(X[0])
    a = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i > 0 else 0.0)
          for j in range(d)] for i in range(d)]
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(d)]
    return solve(a, b)


def predict(w, row):
    return sum(a * b for a, b in zip(w, features(row)))


def main():
    rows = load_rows()
    labels = label_spread(rows)
    ids = list(labels)
    X = [features(rows[i]) for i in ids]
    y = [labels[i]["OVR+"] for i in ids]
    w = fit_ridge(X, y)
    mae = sum(abs(predict(w, rows[i]) - labels[i]["OVR+"]) for i in ids) / len(ids)
    print(f"Players: {len(rows)}, labelled: {spent()}, train MAE: {mae:.2f}")

    new = load_rows(GUESS)
    guesses = [round(predict(w, r), 1) for r in new]
    print(f"New players: {len(new)}")
    print(" Row  Guess")
    for n, g in enumerate(guesses[:10]):
        print(f"{n:>4}  {g:>5.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
