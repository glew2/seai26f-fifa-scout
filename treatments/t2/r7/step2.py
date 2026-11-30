import json
import random
from statistics import mean

from oracle import label
from step1 import load, features, ridge

NEW = "../../../data/guess_reports.csv"


def main():
    rows, new = load(), load(NEW)
    X = features(rows + new)  # same scaling for old and new players
    squared = [x + [0.3 * v * v for v in x] for x in X]

    ids = random.Random(1).sample(range(len(rows)), 50)
    y = [label(i)["OVR+"] for i in ids]

    def error(setting):
        """Leave-one-out mean absolute error on the labelled players."""
        F, penalty = setting
        A = [F[i] for i in ids]
        return mean(abs(ridge(A[:k] + A[k + 1:], y[:k] + y[k + 1:], penalty)(A[k]) - y[k])
                    for k in range(len(ids)))

    settings = [(F, p) for F in (X, squared) for p in (0.3, 1, 3, 10, 30)]
    errors = [error(s) for s in settings]
    best = min(range(len(settings)), key=errors.__getitem__)
    F, penalty = settings[best]
    model = ridge([F[i] for i in ids], y, penalty)
    guesses = [round(min(99, max(1, model(x))), 1) for x in F[len(rows):]]

    print(f"Guessed overall rating for {len(guesses)} new players, learned from {len(ids)} labels")
    print(f"Typical miss (leave-one-out, somewhat optimistic): {errors[best]:.2f} rating points")
    for i, g in enumerate(guesses[:10]):
        print(f"  new row {i:3d}  guessed OVR {g:.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
