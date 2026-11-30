"""Step 7: best trade-offs between how good (OVR+) and how young (Age-) a player is: the Pareto front."""
import json
import numpy as np
from oracle import spent
from step1 import load, find_good_young


def pareto_front(rows, ovr, age):
    """Players no one else beats on both goals (>= OVR and <= Age, strictly better on one)."""
    keep = []
    for i in range(len(rows)):
        dominated = np.any((ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i])))
        if not dominated:
            keep.append(i)
    keep.sort(key=lambda i: (-ovr[i], age[i]))
    return [(int(rows[i]), float(ovr[i]), float(age[i])) for i in keep]


if __name__ == "__main__":
    X, _ = load()
    # Reuse step 1: <= 50 labels, diverse + active search aimed at good young players.
    ranked = find_good_young(X)
    rows = np.array([r for r, *_ in ranked])
    ovr = np.array([o for _, o, _, _ in ranked])
    age = np.array([a for _, _, a, _ in ranked])
    front = pareto_front(rows, ovr, age)
    print(f"Labelled {spent()} players. Best good-vs-young trade-offs (no labelled player is "
          f"both better and younger):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for r, o, a in front:
        print(f"{r:>5} {o:>6.1f} {a:>5.1f}")
    print("Moving down the list: each player is younger but lower rated than the one above.")
    print(json.dumps({"front": [r for r, _, _ in front]}))
