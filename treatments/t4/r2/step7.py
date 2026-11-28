"""Step 7: the best trade-offs between rating (OVR+) and youth (Age-): a Pareto front (<= 50 labels)."""
import json
import numpy as np
from oracle import spent
from step1 import load, scout_young_stars


def pareto(ovr, age):
    """Indices not dominated: nobody else is at least as good on both goals and better on one."""
    keep = []
    for i in range(len(ovr)):
        dom = (ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))
        if not dom.any():
            keep.append(i)
    return keep


if __name__ == "__main__":
    _, names, X = load()
    # Labels: step 1's active search already steers the budget toward good, young players.
    ranked = scout_young_stars(X)
    rows = np.array([r for r, *_ in ranked])
    ovr = np.array([o for _, o, _, _ in ranked])
    age = np.array([a for _, _, a, _ in ranked])
    print(f"Loaded {len(X)} players; labels bought: {spent()}")

    front = sorted(pareto(ovr, age), key=lambda j: (age[j], -ovr[j]))
    print("Best trade-offs (no labelled player is both better-rated and younger):")
    print("  (youngest first: each step up in age buys a higher rating)")
    for j in front:
        print(f"  row {rows[j]:4d}  OVR {ovr[j]:5.1f}  Age {age[j]:4.1f}")
    print(f"{len(front)} players on the front, out of {len(rows)} labelled.")
    print(json.dumps({"front": [int(rows[j]) for j in front]}))
