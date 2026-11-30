"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 labels."""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

from oracle import label

DATA = "../../../data/scout1000.csv"
BUDGET, START, BATCH = 50, 20, 5


def load(path=DATA):
    """Return the free column names and their matrix (goal columns are excluded)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0] if c[-1] not in "+-"]
    return names, np.array([[float(r[c]) for c in names] for r in rows])


def score(ovr, age, known):
    """Closeness to the ideal (best OVR, youngest age) seen so far; higher is better."""
    seen = np.array([[v["OVR+"], v["Age-"]] for v in known.values()])
    lo, hi = seen.min(0), seen.max(0)
    span = np.where(hi > lo, hi - lo, 1)
    good = (np.asarray(ovr) - lo[0]) / span[0]
    old = (np.asarray(age) - lo[1]) / span[1]
    return 1 - np.sqrt(((1 - good) ** 2 + old ** 2) / 2)


def search(X, budget=BUDGET, seed=1):
    """Active learning: label diverse players first, then the most promising ones."""
    km = KMeans(n_clusters=START, n_init=4, random_state=seed).fit(X)
    dist = km.transform(X)
    known = {}
    for k in range(START):
        i = int(dist[:, k].argmin())
        known[i] = label(i)
    while len(known) < budget:
        ids = list(known)
        rest = np.array([i for i in range(len(X)) if i not in known])
        guesses = []
        for goal, sign in (("OVR+", 1), ("Age-", -1)):
            forest = RandomForestRegressor(n_estimators=100, random_state=seed)
            forest.fit(X[ids], [known[i][goal] for i in ids])
            trees = np.array([t.predict(X[rest]) for t in forest.estimators_])
            guesses.append(trees.mean(0) + sign * trees.std(0))  # optimistic guess
        order = np.argsort(-score(*guesses, known))
        for i in rest[order[:min(BATCH, budget - len(known))]]:
            known[int(i)] = label(int(i))
    return known


def best(known, n=10):
    """The labelled players, best first, as (row, score) pairs."""
    ids = list(known)
    s = score([known[i]["OVR+"] for i in ids], [known[i]["Age-"] for i in ids], known)
    return sorted(zip(ids, s.tolist()), key=lambda p: -p[1])[:n]


def main():
    _, X = load()
    known = search(X)
    top = best(known)
    print(f"Labelled {len(known)} players. Best young talents among them:")
    print("rank  row  OVR  Age  score")
    for rank, (i, s) in enumerate(top, 1):
        print(f"{rank:4} {i:4} {known[i]['OVR+']:4.0f} {known[i]['Age-']:4.0f}  {s:.2f}")
    for goal in ("OVR+", "Age-"):
        everyone = np.mean([v[goal] for v in known.values()])
        picked = np.mean([known[i][goal] for i, _ in top])
        print(f"Mean {goal}: picks {picked:.1f} vs all labelled {everyone:.1f}")
    print(json.dumps({"picks": [i for i, _ in top]}))


if __name__ == "__main__":
    main()
