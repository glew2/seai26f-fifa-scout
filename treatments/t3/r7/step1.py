"""Step 1: find unusually good young players, buying at most 50 labels.

"Unusually good" means an OVR well above what is typical for players of the same age.
"Young" means age <= YOUNG_AGE (an assumption the scout can change).
"""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import label

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_RANDOM = 22      # random labels, to learn what is normal
BATCH = 4          # targeted labels bought per model refit
YOUNG_AGE = 23
N_PICKS = 10
KAPPA = 1.0        # bonus for uncertainty when choosing whom to label
SEED = 1


def to_float(text):
    try:
        return float(text)
    except ValueError:
        return 0.0


def load():
    with open(DATA, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    cols = [j for j, name in enumerate(header) if not name.endswith(("+", "-"))]
    return np.array([[to_float(r[j]) for j in cols] for r in rows[1:]])


def fit_predict(X, known, goal):
    """Return the mean and spread of the tree predictions of one goal for all players."""
    idx = list(known)
    model = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2,
                                max_features=0.7, random_state=SEED)
    model.fit(X[idx], [known[i][goal] for i in idx])
    trees = np.array([t.predict(X) for t in model.estimators_])
    return trees.mean(axis=0), trees.std(axis=0)


def estimate(X, known):
    """Best estimates of OVR and age (true values where bought) and OVR uncertainty."""
    ovr, spread = fit_predict(X, known, "OVR+")
    age, _ = fit_predict(X, known, "Age-")
    for i, y in known.items():
        ovr[i], age[i], spread[i] = y["OVR+"], y["Age-"], 0.0
    return ovr, age, spread


def typical_ovr(ovr, age):
    """Median OVR of each player's age peers, taken over the whole population."""
    base = np.zeros(len(ovr))
    for i, a in enumerate(age):
        width = 1.0
        peers = np.abs(age - a) <= width
        while peers.sum() < min(40, len(ovr)):
            width += 0.5
            peers = np.abs(age - a) <= width
        base[i] = np.median(ovr[peers])
    return base


def main():
    X = load()
    n = len(X)
    rng = np.random.default_rng(SEED)
    known = {}

    for i in rng.choice(n, size=min(N_RANDOM, n), replace=False):
        known[int(i)] = label(int(i))

    while len(known) < min(BUDGET, n):
        ovr, age, spread = estimate(X, known)
        score = ovr + KAPPA * spread - typical_ovr(ovr, age)
        # players who look too old are pushed down the queue
        score -= 5.0 * np.maximum(0.0, age - YOUNG_AGE)
        queue = [int(i) for i in np.argsort(-score) if int(i) not in known]
        for i in queue[:min(BATCH, BUDGET - len(known))]:
            known[i] = label(i)

    ovr, age, _ = estimate(X, known)
    base = typical_ovr(ovr, age)
    gain = ovr - base

    # Verified young players first, ranked by how far they beat their age peers.
    def rank_key(i):
        return (-gain[i], age[i], i)

    verified = sorted((i for i in known if known[i]["Age-"] <= YOUNG_AGE), key=rank_key)
    picks = verified[:N_PICKS]
    # Only if too few verified players exist, fill up with model estimates.
    if len(picks) < N_PICKS:
        others = sorted((i for i in range(n) if i not in known),
                        key=lambda i: (age[i] > YOUNG_AGE, -gain[i]))
        picks += others[:N_PICKS - len(picks)]

    print(f"Unusually good young players (age <= {YOUNG_AGE}); "
          f"{len(known)} players labelled out of {n}.")
    print("'Above peers' = OVR minus the estimated median OVR of players of similar age.")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'age':>4} {'peers':>6} {'above':>6}  source")
    for rank, i in enumerate(picks, 1):
        source = "verified" if i in known else "ESTIMATE"
        print(f"{rank:>4} {i:>5} {ovr[i]:>5.0f} {age[i]:>4.0f} "
              f"{base[i]:>6.1f} {gain[i]:>+6.1f}  {source}")
    print("Note: these are the best found among the labelled players, "
          "not a proven top 10 of the whole file.")
    print(json.dumps({"picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
