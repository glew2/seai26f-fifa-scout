import csv
import json
import random
from statistics import mean, pstdev

from oracle import label

DATA = "../../../data/scout1000.csv"
GOALS = ("OVR+", "Age-")


def load(path=DATA):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def features(rows):
    """Standardized free columns, one vector per row."""
    cols = []
    for name in rows[0]:
        if name not in GOALS:
            values = [float(r[name]) for r in rows]
            m, s = mean(values), pstdev(values) or 1
            cols.append([(v - m) / s for v in values])
    return [list(x) for x in zip(*cols)]


def ridge(X, y, penalty=5.0):
    """Fit ridge regression and return a prediction function."""
    base = mean(y)
    n = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (penalty if i == j else 0) for j in range(n)]
         + [sum(x[i] * (v - base) for x, v in zip(X, y))] for i in range(n)]
    for i in range(n):  # Gauss-Jordan; the penalty keeps pivots positive
        A[i] = [a / A[i][i] for a in A[i]]
        for k in range(n):
            if k != i:
                factor = A[k][i]
                A[k] = [a - factor * b for a, b in zip(A[k], A[i])]
    weights = [row[n] for row in A]
    return lambda x: base + sum(w * v for w, v in zip(weights, x))


def search(X, budget=50, start=20, batch=5, seed=1):
    """Label random players, then repeatedly label the most promising ones.

    Returns (labels by row, score function of a label)."""
    known = {i: label(i) for i in random.Random(seed).sample(range(len(X)), start)}
    scale = {g: (mean(v[g] for v in known.values()),
                 pstdev(v[g] for v in known.values()) or 1) for g in GOALS}

    def score(lab):
        """High rating and low age, both in standard deviations."""
        ovr, age = ((lab[g] - scale[g][0]) / scale[g][1] for g in GOALS)
        return ovr - age

    while len(known) < budget:
        ids = list(known)
        models = {g: ridge([X[i] for i in ids], [known[i][g] for i in ids]) for g in GOALS}
        guess = {i: score({g: models[g](X[i]) for g in GOALS})
                 for i in range(len(X)) if i not in known}
        for i in sorted(guess, key=guess.get, reverse=True)[:min(batch, budget - len(known))]:
            known[i] = label(i)
    return known, score


def main():
    known, score = search(features(load()))
    picks = sorted(known, key=lambda i: score(known[i]), reverse=True)[:10]
    print("Unusually good young players (high rating for a low age)")
    print(f"Best 10 of the {len(known)} players labelled:")
    for i in picks:
        print(f"  row {i:4d}  OVR {known[i]['OVR+']:.0f}  age {known[i]['Age-']:.0f}"
              f"  score {score(known[i]):.2f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
