"""Step 8: which one stat should each youngster work on to raise his rating most?

Reuses step2: it labels a diverse set of up to 50 players and fits a ridge
regression from the standardised free columns to OVR+. Each standardised
weight is turned back into OVR+ points per raw stat point. For each youngster,
every column gets a realistic training gain: up to +10 points, capped at the
best value seen in the pool. The advice is the column whose gain adds the most
predicted OVR+.
"""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import load
from step2 import guess_ovr, GUESS_PATH

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 10.0  # stat points of training considered


def best_stat(rows=YOUNGSTERS, seed=0, step=STEP):
    """Return (advice {row: column}, gains {row: OVR+ gain}, labels)."""
    _, labels, model = guess_ovr(seed=seed)
    head, X, goals = load()
    _, Xg, _ = load(GUESS_PATH)
    scaler = StandardScaler().fit(np.vstack([X, Xg]))  # same scaling as step2
    names = [h for h in head if h not in goals]
    per_point = model.coef_ / scaler.scale_  # OVR+ per raw stat point
    top = X.max(axis=0)

    advice, gains = {}, {}
    for r in rows:
        gain = per_point * np.clip(top - X[r], 0, step)
        j = int(np.argmax(gain))
        advice[r], gains[r] = names[j], float(gain[j])
    return advice, gains, labels


if __name__ == "__main__":
    advice, gains, labels = best_stat()
    _, X, _ = load()
    print(f"Labelled {spent()} players to fit the rating model.")
    print(f"{'row':>5} {'stat to train':>20} {'pred. OVR+ gain':>16}")
    for r in YOUNGSTERS:
        print(f"{r:>5} {advice[r]:>20} {gains[r]:>16.2f}")
    print(json.dumps({"advice": {str(r): advice[r] for r in YOUNGSTERS}}))
