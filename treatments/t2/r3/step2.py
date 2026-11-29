"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Strategy:
  1. Reuse step1's proxy quality to spread the label budget evenly across the
     quality range (not just the top), so the model sees weak and strong players.
  2. Fit a small ridge regression OVR ~ free features on the labelled players.
  3. Predict OVR+ for every player in guess_reports.csv.
"""
import json

from oracle import label, BudgetSpent
from step1 import load, mean, num, proxy_quality, FACE, GK, BUDGET

GUESS = "../../../data/guess_reports.csv"


def features(row):
    face = sorted((num(row.get(c)) or 0.0 for c in FACE), reverse=True)
    return [1.0, proxy_quality(row), mean(row, FACE), mean(row, GK),
            sum(face[:3]) / 3, num(row.get("Reactions")) or 0.0,
            num(row.get("Composure")) or 0.0]


def label_spread(rows, budget=BUDGET):
    """Label players evenly spaced along the proxy-quality ranking."""
    order = sorted(range(len(rows)), key=lambda i: proxy_quality(rows[i]))
    picks = sorted({order[round(k * (len(order) - 1) / (budget - 1))] for k in range(budget)})
    labels = {}
    for i in picks:
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    return labels


def solve(A, b):
    n = len(b)
    M = [A[r][:] + [b[r]] for r in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[c][c]:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[r][n] / M[r][r] if M[r][r] else 0.0 for r in range(n)]


def fit(X, y, lam=1.0):
    d = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i > 0 else 0.0)
          for j in range(d)] for i in range(d)]
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(d)]
    return solve(A, b)


def predict(w, row):
    return sum(a * b for a, b in zip(w, features(row)))


def main():
    rows = load()
    labels = label_spread(rows)
    idx = list(labels)
    X = [features(rows[i]) for i in idx]
    y = [labels[i]["OVR+"] for i in idx]
    w = fit(X, y)
    mae = sum(abs(predict(w, rows[i]) - t) for i, t in zip(idx, y)) / len(y)
    print(f"Labelled {len(idx)} players; training MAE {mae:.2f}")

    guess_rows = load(GUESS)
    guesses = [round(predict(w, r), 2) for r in guess_rows]
    print("Row  Guess  Proxy")
    for k, (r, g) in enumerate(zip(guess_rows[:10], guesses)):
        print(f"{k:>3}  {g:>5.1f}  {proxy_quality(r):>5.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
