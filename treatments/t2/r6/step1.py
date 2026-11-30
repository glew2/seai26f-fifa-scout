"""Step 1: find unusually good (high OVR+) young (low Age-) players with at most 50 labels."""
import csv
import json
import math
import random

from oracle import label

DATA = "../../../data/scout1000.csv"
GOALS = ("OVR+", "Age-")


def load(path=DATA):
    """Return (feature names, rows of standardized free columns)."""
    with open(path, newline="") as f:
        records = list(csv.DictReader(f))
    names = [k for k in records[0] if not k.endswith(("+", "-"))]
    columns = []
    for name in names:
        values = [float(r[name]) for r in records]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) or 1.0
        columns.append([(v - mean) / sd for v in values])
    return names, [list(row) for row in zip(*columns)]


def ridge(X, y, penalty=5.0):
    """Fit ridge regression; return a prediction function."""
    mean = sum(y) / len(y)
    rows = [[1.0] + x for x in X]
    n = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) + (penalty if i == j else 0.0)
          for j in range(n)] for i in range(n)]
    b = [sum(r[i] * (v - mean) for r, v in zip(rows, y)) for i in range(n)]
    for i in range(n):  # Gaussian elimination (matrix is positive definite)
        for k in range(i + 1, n):
            factor = A[k][i] / A[i][i]
            A[k] = [a - factor * c for a, c in zip(A[k], A[i])]
            b[k] -= factor * b[i]
    w = [0.0] * n
    for i in reversed(range(n)):
        w[i] = (b[i] - sum(A[i][j] * w[j] for j in range(i + 1, n))) / A[i][i]
    return lambda x: mean + w[0] + sum(a * c for a, c in zip(w[1:], x))


def scorer(known):
    """Score = standard deviations of OVR above average plus those of youth."""
    stats = {}
    for goal in GOALS:
        values = [v[goal] for v in known.values()]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) or 1.0
        stats[goal] = (mean, sd)

    def score(v):
        z = {g: (v[g] - stats[g][0]) / stats[g][1] for g in GOALS}
        return z["OVR+"] - z["Age-"]
    return score


def search(X, budget=50, start=20, seed=1):
    """Active learning: label a random start, then the most promising players."""
    rng = random.Random(seed)
    known = {i: label(i) for i in rng.sample(range(len(X)), start)}
    # The scoring scale is fixed by the random (unbiased) start.
    score = scorer(known)
    while len(known) < budget:
        models = {g: ridge([X[i] for i in known], [known[i][g] for i in known])
                  for g in GOALS}

        def promise(i):
            guess = score({g: models[g](X[i]) for g in GOALS})
            novelty = min(math.dist(X[i], X[j]) for j in known)
            return guess + 0.05 * novelty

        best = max((i for i in range(len(X)) if i not in known), key=promise)
        known[best] = label(best)
    return known, score


def main():
    _, X = load()
    known, score = search(X)
    picks = sorted(known, key=lambda i: score(known[i]), reverse=True)[:10]
    print(f"Labelled {len(known)} players. Top 10 good young players:")
    print("rank  row   OVR  age  score")
    for rank, i in enumerate(picks, 1):
        v = known[i]
        print(f"{rank:>4} {i:>4} {v['OVR+']:>5.0f} {v['Age-']:>4.0f} {score(v):>6.2f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
