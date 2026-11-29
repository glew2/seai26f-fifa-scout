"""Step 10: does our scouting method beat just picking players at random?

Reuses step1: its active-learning search (find_young_stars) labels players and
picks the top 10 by distance to heaven (high OVR+, young Age-). To leave room
for a fair baseline inside the 50-label budget, the method gets 40 labels and a
random draw of 10 players gets the rest (re-labelling a player is free).
Both groups are scored with step1's d2h on the same scale, set by every label
bought. A one-sided permutation test on mean d2h decides the answer. The
verdict is "yes" only if the method's picks are closer to heaven and p < 0.05.
"""
import json

import numpy as np

from oracle import label, spent
from step1 import d2h, find_young_stars, BUDGET

N_RANDOM = 10


def method_vs_random(seed=0, n_perm=10000):
    """Return (method picks, random picks, d2h per row, p-value, labels)."""
    rng = np.random.default_rng(seed)
    picks, labels, _ = find_young_stars(k=10, budget=BUDGET - N_RANDOM, seed=seed)
    rand = [int(i) for i in rng.choice(1000, N_RANDOM, replace=False)]
    for i in rand:
        if i not in labels:
            labels[i] = label(i)

    idx = sorted(labels)
    o = np.array([labels[i]["OVR+"] for i in idx])
    a = np.array([labels[i]["Age-"] for i in idx])
    d = dict(zip(idx, d2h(o, a, o.min(), o.max(), a.min(), a.max())))

    dm = np.array([d[i] for i in picks])
    dr = np.array([d[i] for i in rand])
    obs = dr.mean() - dm.mean()  # positive: method is closer to heaven
    both = np.concatenate([dm, dr])
    n = len(dm)
    perm = []
    for _ in range(n_perm):
        p = rng.permutation(both)
        perm.append(p[n:].mean() - p[:n].mean())
    pval = (np.sum(np.array(perm) >= obs) + 1) / (n_perm + 1)
    return picks, rand, d, obs, pval, labels


if __name__ == "__main__":
    picks, rand, d, obs, p, labels = method_vs_random()
    print(f"Labelled {spent()} players ({BUDGET - N_RANDOM} for the method, "
          f"{N_RANDOM} random).")
    for name, rows in (("Method picks", picks), ("Random picks", rand)):
        print(f"{name}:")
        print(f"{'row':>6} {'OVR':>6} {'Age':>5} {'d2h':>6}")
        for i in rows:
            print(f"{i:>6} {labels[i]['OVR+']:>6.1f} {labels[i]['Age-']:>5.1f} "
                  f"{d[i]:>6.3f}")
        print(f"  mean d2h = {np.mean([d[i] for i in rows]):.3f}, "
              f"mean OVR = {np.mean([labels[i]['OVR+'] for i in rows]):.1f}, "
              f"mean age = {np.mean([labels[i]['Age-'] for i in rows]):.1f}")
    print(f"Method improves mean d2h by {obs:.3f}; one-sided permutation p = {p:.4f}")
    yes = obs > 0 and p < 0.05
    print("Answer: " + ("yes - the scouting method beats random picking."
                        if yes else "no - the method is not reliably better than random."))
    print(json.dumps({"verdict": "yes" if yes else "no",
                      "picks": [int(i) for i in picks]}))
