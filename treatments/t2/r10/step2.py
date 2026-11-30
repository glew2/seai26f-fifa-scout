"""Step 2: guess OVR+ for new players from their free stats, using <=50 oracle labels."""
import json
import os

from oracle import label, spent
from step1 import load, features, standardize, ridge_fit, BUDGET

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def loo_error(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        f = ridge_fit(X[:k] + X[k + 1:], y[:k] + y[k + 1:], lam)
        err += (f(X[k]) - y[k]) ** 2
    return err / len(X)


def guess_ovr():
    _, pool = load()
    _, new = load(GUESS)
    F = standardize([features(r) for r in pool + new])
    Fp, Fn = F[:len(pool)], F[len(pool):]

    # Label a spread of players: evenly spaced along overall skill level
    order = sorted(range(len(pool)), key=lambda i: Fp[i][0] + Fp[i][1])
    step = len(order) / BUDGET
    ids = sorted({order[int(step * (j + 0.5))] for j in range(BUDGET)})
    y = [label(i)["OVR+"] for i in ids]
    X = [Fp[i] for i in ids]

    lam = min((0.1, 1.0, 3.0, 10.0), key=lambda l: loo_error(X, y, l))
    f = ridge_fit(X, y, lam)
    return [round(f(x), 1) for x in Fn], lam, loo_error(X, y, lam)


if __name__ == "__main__":
    guesses, lam, mse = guess_ovr()
    print(f"Labelled {spent()} players; ridge lambda={lam}, LOO RMSE={mse ** 0.5:.2f}")
    print("First 10 guesses:", guesses[:10])
    print(json.dumps({"guesses": guesses}))
