"""Step 2: guess OVR+ of new players from their free stats, using at most 50 labels."""
import csv
import json
import math
import os
import random
import tempfile

from oracle import label, spent
from step1 import DATA, load, ridge

NEW = "../../../data/guess_reports.csv"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def features():
    """Standardize both files together with step1.load and add goalkeeper terms."""
    old, new = read(DATA), read(NEW)
    records = old + new
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "both.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(old[0]))
            writer.writeheader()
            writer.writerows(records)
        names, X = load(path)
    gk = [i for i, name in enumerate(names) if name.startswith("GK ")]
    for r, x in zip(records, X):
        # Goalkeepers repeat their GK stats in the six headline columns.
        keeper = float(all(float(r[a]) == float(r[b]) for a, b in
                           (("PAC", "GK Diving"), ("SHO", "GK Handling"),
                            ("PAS", "GK Kicking"))))
        x.extend([keeper * x[i] for i in gk] + [3 * keeper])
    return X[:len(old)], X[len(old):]


def representatives(X, k=50, rounds=10, seed=1):
    """k-means; return the real player nearest to each cluster centre."""
    centres = random.Random(seed).sample(X, k)
    for _ in range(rounds):
        groups = [[] for _ in centres]
        for x in X:
            groups[min(range(k), key=lambda j: math.dist(x, centres[j]))].append(x)
        centres = [[sum(c) / len(g) for c in zip(*g)] if g else old
                   for g, old in zip(groups, centres)]
    return sorted({min(range(len(X)), key=lambda i: math.dist(X[i], c))
                   for c in centres})


def main():
    X, new = features()
    chosen = representatives(X)
    A = [X[i] for i in chosen]
    y = [label(i)["OVR+"] for i in chosen]

    def error(penalty):
        """Leave-one-out mean absolute error."""
        return sum(abs(ridge(A[:i] + A[i + 1:], y[:i] + y[i + 1:], penalty)(A[i]) - y[i])
                   for i in range(len(y))) / len(y)

    errors = {p: error(p) for p in (0.3, 1.0, 3.0, 10.0, 30.0)}
    penalty = min(errors, key=errors.get)
    model = ridge(A, y, penalty)
    guesses = [round(min(99.0, max(1.0, model(x))), 1) for x in new]

    print(f"Labelled {spent()} players; ridge penalty {penalty}.")
    print(f"Typical error (leave-one-out on labelled players): {errors[penalty]:.2f} OVR points")
    print("new row  guessed OVR")
    for i, g in enumerate(guesses):
        print(f"{i:>7}  {g:>11.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
