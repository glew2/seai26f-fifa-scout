"""Step 7: the best trade-offs between rating (OVR+) and youth (Age-), as a Pareto front."""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import Labeller, active_search, bounds_of, heaven_distance, load


def pareto_front(ovr, age):
    """Indices not dominated by anyone: no other player is at least as good and as young, and strictly better in one."""
    keep = []
    for j in range(len(ovr)):
        dominated = np.any((ovr >= ovr[j]) & (age <= age[j]) & ((ovr > ovr[j]) | (age < age[j])))
        if not dominated:
            keep.append(j)
    return keep


def main():
    _, _, X, _ = load()
    Xs = StandardScaler().fit_transform(X)

    # Spend the budget like step 1: aim the labels at the good-and-young region.
    cache = active_search(Xs, lab=Labeller())
    rows = list(cache)
    ovr = np.array([cache[i]["OVR+"] for i in rows])
    age = np.array([cache[i]["Age-"] for i in rows])

    # The front uses real labels only, so every trade-off shown is a verified fact.
    front = sorted(pareto_front(ovr, age), key=lambda j: (age[j], -ovr[j]))
    d = heaven_distance(ovr, age, bounds_of(ovr, age))

    print(f"Labelled {spent()} players; {len(front)} are on the best trade-off front.")
    print("Each player below is unbeatable: nobody labelled is both better-rated and younger.")
    print(f"{'row':>5} {'OVR+':>6} {'Age-':>5} {'dist':>6}")
    for j in front:
        print(f"{rows[j]:>5} {ovr[j]:>6.1f} {age[j]:>5.1f} {d[j]:>6.3f}")
    print(json.dumps({"front": [int(rows[j]) for j in front]}))


if __name__ == "__main__":
    main()
