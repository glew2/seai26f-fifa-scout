"""Step 7: best trade-offs between how good a player is and how young he is.

Idea: find the Pareto front of OVR+ (higher is better) vs Age- (younger is
better). A player is on the front if no other player is at least as good
and at least as young, while strictly better on one of the two. Players
with identical (age, OVR) on the front are all kept.
"""
import json

import numpy as np

from step1 import load


def pareto_front(header, X):
    """Return front rows sorted youngest first, plus the age and OVR arrays."""
    ovr = X[:, header.index("OVR+")]
    age = X[:, header.index("Age-")]
    front, best = [], -np.inf
    for a in np.unique(age):                     # youngest first
        idx = np.where(age == a)[0]
        top = ovr[idx].max()
        if top > best:                           # beats every younger player
            front += sorted(int(i) for i in idx[ovr[idx] == top])
            best = top
    return front, age, ovr


def main():
    header, X = load()
    front, age, ovr = pareto_front(header, X)
    print(f"Players: {len(X)}; best trade-offs: {len(front)}")
    print("Each player is the best-rated at his age that beats everyone younger\n")
    print(f"{'row':>5} {'age':>4} {'OVR':>4}")
    for i in front:
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
