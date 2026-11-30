"""Step 2: guess a player's overall rating (OVR+) from his stats."""
import json
import math

import step1
from oracle import spent

NEW = "../../../data/guess_reports.csv"


def solve(A, b):
    """Solve A w = b by Gaussian elimination (A is positive definite)."""
    M = [row + [v] for row, v in zip(A, b)]
    n = len(M)
    for c in range(n):
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [a - f * p for a, p in zip(M[r], M[c])]
    w = [0.0] * n
    for r in reversed(range(n)):
        w[r] = (M[r][n] - sum(M[r][c] * w[c] for c in range(r + 1, n))) / M[r][r]
    return w


def fit(X, y, width, ridge):
    """Kernel ridge regression; return a function that guesses one player."""
    def kernel(a, b):
        return math.exp(-math.dist(a, b) ** 2 / (2 * width ** 2))
    mean = sum(y) / len(y)
    A = [[kernel(a, b) + (ridge if i == j else 0) for j, b in enumerate(X)]
         for i, a in enumerate(X)]
    w = solve(A, [v - mean for v in y])
    return lambda x: mean + sum(wi * kernel(x, a) for wi, a in zip(w, X))


def main():
    rows, X = step1.load()
    step1.START = step1.BUDGET  # all labels spread out: we want to learn every kind of player
    known = step1.search(X)
    A = [X[i] for i in known]
    y = [known[i]["OVR+"] for i in known]

    def error(setting):
        """Leave-one-out mean absolute error."""
        return sum(abs(fit(A[:i] + A[i+1:], y[:i] + y[i+1:], *setting)(A[i]) - y[i])
                   for i in range(len(y))) / len(y)

    err, best = min((error((w, r)), (w, r))
                    for w in (1, 2, 4, 8) for r in (0.001, 0.01, 0.1))
    knn = sum(abs(step1.predict(i, X, [j for j in known if j != i] and
                                {j: v for j, v in known.items() if j != i})["OVR+"]
                  - known[i]["OVR+"]) for i in known) / len(known)

    # Scale the new players with the same ranges as the training file.
    names = [n for n in rows[0] if n[-1] not in "+-"]
    ranges = [(min(float(r[n]) for r in rows), max(float(r[n]) for r in rows)) for n in names]
    with open(NEW, newline="", encoding="utf-8-sig") as f:
        new = list(step1.csv.DictReader(f))
    model = fit(A, y, *best)
    guesses = [round(model([(float(r[n]) - lo) / (hi - lo or 1)
                            for n, (lo, hi) in zip(names, ranges)]), 2) for r in new]

    print(f"Labelled {spent()} players to learn from.")
    print(f"Typical error (leave-one-out): {err:.2f} OVR points "
          f"(step 1's nearest-neighbour guess: {knn:.2f}).")
    print("new player  guessed OVR")
    for i, g in enumerate(guesses):
        print(f"{i:10} {g:12.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
