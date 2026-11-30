"""Step 2: guess a player's overall rating (OVR+) from his free stats, using at most 50 labels."""
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, Labeller, forest_predict, initial_rows, load

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def main():
    _, free, X, _ = load()
    _, _, G, _ = load(GUESS)
    scaler = StandardScaler().fit(np.r_[X, G])
    Xs, Gs = scaler.transform(X), scaler.transform(G)

    # Spend the whole budget on a diverse sample: one player per k-means cluster.
    lab = Labeller()
    rows = [i for i in initial_rows(Xs, k=BUDGET)][: lab.left()]
    y = np.array([lab.get(i)["OVR+"] for i in rows])

    # Blend a linear model with step 1's random forest.
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30))
    cv = cross_val_predict(ridge, Xs[rows], y, cv=5)
    ridge.fit(Xs[rows], y)
    both = np.r_[Xs, Gs]
    rf_mean, _ = forest_predict(both, rows, y)
    guesses = 0.5 * ridge.predict(Gs) + 0.5 * rf_mean[len(Xs):]

    print(f"Labelled {spent()} players; ridge alpha={ridge.alpha_:.3g}, "
          f"ridge 5-fold MAE={np.mean(np.abs(cv - y)):.2f}")
    print(f"Guessed OVR+ for {len(G)} new players (first 10 shown):")
    for i, g in enumerate(guesses[:10]):
        print(f"  row {i:>3}: {g:6.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))


if __name__ == "__main__":
    main()
