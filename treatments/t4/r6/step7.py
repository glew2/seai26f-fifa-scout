"""Step 7: the best trade-offs between how good a player is (OVR+) and how young he is (Age-)."""
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from oracle import label, spent
from step1 import BATCH, BUDGET, load, search


def front(ovr, age):
    """Positions of players that nobody beats on one goal while at least matching on the other."""
    return [i for i, (o, a) in enumerate(zip(ovr, age))
            if not np.any((ovr >= o) & (age <= a) & ((ovr > o) | (age < a)))]


def spread(X, known, n):
    """Pick up to n unlabelled players along the optimistically predicted trade-off front."""
    ids = list(known)
    rest = np.array([i for i in range(len(X)) if i not in known])
    guesses = []
    for goal, sign in (("OVR+", 1), ("Age-", -1)):
        forest = RandomForestRegressor(n_estimators=100, random_state=1)
        forest.fit(X[ids], [known[i][goal] for i in ids])
        trees = np.array([t.predict(X[rest]) for t in forest.estimators_])
        guesses.append(trees.mean(0) + sign * trees.std(0))
    ovr, age = guesses
    picks, left = [], np.arange(len(rest))
    while len(picks) < n and len(left):
        line = left[front(ovr[left], age[left])]
        line = line[np.argsort(age[line])]
        k = min(n - len(picks), len(line))
        picks += [int(rest[j]) for j in line[np.linspace(0, len(line) - 1, k).round().astype(int)]]
        left = np.setdiff1d(left, line)
    return picks


def main():
    _, X = load()
    known = search(X, budget=30)  # step 1 gives a first picture; the rest goes along the whole front
    while len(known) < BUDGET:
        for i in spread(X, known, min(BATCH, BUDGET - len(known))):
            known[i] = label(i)

    ids = list(known)
    ovr, age = (np.array([known[i][g] for i in ids]) for g in ("OVR+", "Age-"))
    best = sorted((ids[k] for k in front(ovr, age)), key=lambda i: (known[i]["Age-"], i))

    print(f"Labelled {spent()} players. Best trade-offs between rating and youth among them:")
    print(" row  Age  OVR")
    for i in best:
        print(f"{i:4} {known[i]['Age-']:4.0f} {known[i]['OVR+']:4.0f}")
    print("Reading down the list, each step up in age buys a higher rating.")
    print("No other labelled player is both at least as young and at least as good (and better on one).")
    print(f"The other {len(X) - len(known)} players were not labelled, so some of them may beat this list.")
    print(json.dumps({"front": best}))


if __name__ == "__main__":
    main()
