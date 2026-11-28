"""Step 7: best trade-offs between how good a player is and how young he is.

Approach: reuse step1's loader. A player is on the trade-off front (Pareto front)
if no other player is both at least as good (OVR+) and at least as young (Age-),
and strictly better in one of the two. Players tied on both are all kept.
"""
import json

import numpy as np

from step1 import load_data


def pareto_front(ovr, age):
    """Rows not dominated on (max OVR, min age), youngest first."""
    front, best_younger = [], -np.inf
    for a in np.unique(age):
        group = np.where(age == a)[0]
        top = ovr[group].max()
        if top > best_younger:
            front += sorted(int(i) for i in group if ovr[i] == top)
            best_younger = top
    return front


def main():
    header, data = load_data()
    ovr = data[:, header.index("OVR+")]
    age = data[:, header.index("Age-")]
    front = pareto_front(ovr, age)

    print(f"Loaded {len(data)} players.")
    print("Best trade-offs: no other player is both better-rated and as young (or younger).\n")
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4}")
    for i in front:
        print(f"{i:>5} {int(age[i]):>4} {int(ovr[i]):>4}")
    print(f"\n{len(front)} players on the trade-off front.")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
