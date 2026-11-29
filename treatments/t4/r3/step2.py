"""Step 2: guess OVR+ for new players from their free stats.

Reuses step1's loader and diverse seeding: label a spread-out set of up to
50 players (farthest-point sampling on standardised free columns), fit a
ridge regression from free columns to OVR+, then predict the new players.
"""
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent
from step1 import load, diverse_seed, BUDGET

GUESS_PATH = "../../../data/guess_reports.csv"


def guess_ovr(budget=BUDGET, seed=0):
    """Return (OVR+ guesses for the guess file, labelled rows, fitted model)."""
    _, X, _ = load()
    _, Xg, _ = load(GUESS_PATH)
    scaler = StandardScaler().fit(np.vstack([X, Xg]))
    Xs, Xgs = scaler.transform(X), scaler.transform(Xg)

    labels = {}
    for i in diverse_seed(Xs, budget, np.random.default_rng(seed)):
        if i not in labels and spent() < budget:
            try:
                labels[i] = label(int(i))["OVR+"]
            except BudgetSpent:
                break

    idx = sorted(labels)
    model = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(
        Xs[idx], [labels[i] for i in idx])
    return model.predict(Xgs), labels, model


if __name__ == "__main__":
    guesses, labels, model = guess_ovr()
    print(f"Labelled {spent()} players; ridge alpha = {model.alpha_:.3g}")
    print(f"Guessed OVR+ for {len(guesses)} new players "
          f"(mean {np.mean(guesses):.1f}, min {np.min(guesses):.1f}, "
          f"max {np.max(guesses):.1f}). First 10:")
    for r, g in enumerate(guesses[:10]):
        print(f"  row {r:>3}: OVR+ ~ {g:.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))
