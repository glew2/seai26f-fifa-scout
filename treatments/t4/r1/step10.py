"""Step 10: does our scouting method beat picking players at random?

The 50-label budget is split: step 1's active search gets 40 labels and picks its
top 10 (step 1's ranking); the other 10 labels go to 10 players drawn uniformly at
random from the pool. Both groups are scored with step 1's utility (high OVR+,
low Age-), using all labelled players as the reference. A one-sided permutation
test checks whether the method's picks score higher than the random picks.
"""
import json

import numpy as np

from oracle import spent
from step1 import BUDGET, active_search, get, load, rank_labelled, utility

N_PICK = 10
N_RANDOM = 10


def main():
    _, _, X = load()
    labels = active_search(X, budget=BUDGET - N_RANDOM)
    picks = [r[0] for r in rank_labelled(labels)[:N_PICK]]

    rng = np.random.default_rng(0)
    rand = [int(i) for i in rng.choice(len(X), N_RANDOM, replace=False)]
    for i in rand:
        get(labels, i)

    idx = sorted(labels)
    ref_o = np.array([labels[i]["OVR+"] for i in idx])
    ref_a = np.array([labels[i]["Age-"] for i in idx])

    def scores(rows):
        o = np.array([labels[i]["OVR+"] for i in rows])
        a = np.array([labels[i]["Age-"] for i in rows])
        return o, a, utility(o, a, ref_o, ref_a)

    mo, ma, mu = scores(picks)
    ro, ra, ru = scores(rand)
    diff = mu.mean() - ru.mean()
    both = np.concatenate([mu, ru])
    perm = []
    for _ in range(5000):
        p = rng.permutation(both)
        perm.append(p[:N_PICK].mean() - p[N_PICK:].mean())
    p = (np.sum(np.array(perm) >= diff) + 1) / (len(perm) + 1)

    print(f"Labelled {spent()} players (budget {BUDGET}): "
          f"{BUDGET - N_RANDOM} for the method, {N_RANDOM} for a random baseline.")
    print(f"{'group':>8} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")
    print(f"{'method':>8} {mo.mean():>9.1f} {ma.mean():>9.1f} {mu.mean():>11.2f}")
    print(f"{'random':>8} {ro.mean():>9.1f} {ra.mean():>9.1f} {ru.mean():>11.2f}")
    print(f"Score difference = {diff:.2f}, one-sided permutation p = {p:.4f}")
    yes = diff > 0 and p < 0.05
    print("Answer: " + ("yes - the method's picks are clearly better than random picks." if yes
                        else "no - the method's picks are not reliably better than random picks."))
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
