"""Step 7: best trade-offs between rating (OVR+) and youth (Age-).

Approach: a player is on the trade-off list (Pareto front) if no other
player is both at least as good (OVR+ >=) and at least as young (Age- <=),
and strictly better on one of them. Reuses step 1's loader.
"""
import json

import numpy as np

from step1 import load


def pareto_front(ovr, age):
    better_or_eq = (ovr[None, :] >= ovr[:, None]) & (age[None, :] <= age[:, None])
    strict = (ovr[None, :] > ovr[:, None]) | (age[None, :] < age[:, None])
    dominated = (better_or_eq & strict).any(axis=1)
    front = np.where(~dominated)[0]
    return sorted(front, key=lambda i: (age[i], -ovr[i], i))


def main():
    header, X = load()
    ovr = X[:, header.index("OVR+")]
    age = X[:, header.index("Age-")]
    front = pareto_front(ovr, age)
    print("Best trade-offs between rating and youth (no player is both "
          "better and younger):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4}")
    for i in front:
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f}")
    print(f"\n{len(front)} players on the trade-off list. Moving down the list, "
          "each extra year of age buys a higher rating.")
    print(json.dumps({"front": [int(i) for i in front]}))


if __name__ == "__main__":
    main()
