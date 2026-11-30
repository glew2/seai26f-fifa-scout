"""Step 3: do players with more skill moves really have higher ratings (OVR+)?"""
import json

import numpy as np

from oracle import label, spent
from step1 import BUDGET, load


def main():
    names, X = load()
    skill = X[:, names.index("Skill moves")]
    rng = np.random.default_rng(1)

    # Skill moves 1 is the goalkeeper default, so including it would mix up position with tricks.
    levels = [int(v) for v in np.unique(skill) if v > 1]
    pools = {v: list(rng.permutation(np.flatnonzero(skill == v))) for v in levels}

    # Random players, taken from each skill level in turn so that rare levels are covered.
    ids = []
    while len(ids) < BUDGET and any(pools.values()):
        for v in levels:
            if pools[v] and len(ids) < BUDGET:
                ids.append(int(pools[v].pop()))

    x = skill[ids]
    y = np.array([label(i)["OVR+"] for i in ids])
    r = np.corrcoef(x, y)[0, 1]
    shuffled = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(10000)])
    p = (1 + np.sum(shuffled >= r)) / (1 + len(shuffled))
    verdict = "yes" if r > 0 and p < 0.05 else "no"

    print(f"Labelled {spent()} outfield players (skill moves 1, mainly goalkeepers, left out).")
    print("skill moves  players in file  labelled  mean OVR")
    for v in levels:
        print(f"{v:11} {np.sum(skill == v):16} {np.sum(x == v):9} {y[x == v].mean():9.1f}")
    print(f"Correlation between skill moves and OVR: {r:.2f} (one-sided permutation p = {p:.4f})")
    if verdict == "yes":
        print("Yes: players with more skill moves tend to be rated higher.")
    else:
        print("No: this sample gives no clear evidence that more skill moves means a higher rating.")
    print("This is an association only; it does not show that learning tricks raises a rating.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
