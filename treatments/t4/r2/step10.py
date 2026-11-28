"""Step 10: does our scouting method beat picking players at random?

Approach: our method is step 1's pick list (10 young players whose OVR+ most
beats the age-expected rating). We compare it with 10,000 random draws of 10
players, both from all players and from young players only. We score each
set on the scout's two goals (mean OVR+ higher, mean Age- lower) and on how
many picks sit on step 7's rating/youth trade-off list. The p-value is the
share of random draws that do at least as well as our picks.
Caveat: step 1 uses OVR+ to choose players, so winning on OVR+ is expected.
The test shows how large the edge is, not an independent validation.
"""
import json

import numpy as np

from step1 import load, unusually_good_young, YOUNG_MAX_AGE
from step7 import pareto_front

N_DRAWS = 10000


def main():
    header, X = load()
    picks, ovr, age, _, _ = unusually_good_young(header, X)
    picks = [int(i) for i in picks]
    k = len(picks)
    on_front = np.zeros(len(X), bool)
    on_front[pareto_front(ovr, age)] = True

    def score(idx):
        return ovr[idx].mean(), age[idx].mean(), on_front[idx].sum()

    p_ovr, p_age, p_front = score(picks)
    print(f"Our method (step 1) picks: {picks}")
    print(f"  mean OVR+ {p_ovr:.1f}, mean age {p_age:.1f}, "
          f"{p_front} of {k} on the trade-off list\n")

    rng = np.random.default_rng(0)
    pools = {"all players": np.arange(len(X)),
             f"young (age <= {YOUNG_MAX_AGE})": np.where(age <= YOUNG_MAX_AGE)[0]}
    print(f"{'random baseline':<20} {'mean OVR':>8} {'p(OVR)':>7} {'mean age':>8} "
          f"{'p(age)':>7} {'on front':>8} {'p(front)':>8}")
    pvals = {}
    for name, pool in pools.items():
        draws = np.array([rng.choice(pool, k, replace=False) for _ in range(N_DRAWS)])
        r_ovr, r_age = ovr[draws].mean(axis=1), age[draws].mean(axis=1)
        r_front = on_front[draws].sum(axis=1)
        p1 = (np.sum(r_ovr >= p_ovr) + 1) / (N_DRAWS + 1)
        p2 = (np.sum(r_age <= p_age) + 1) / (N_DRAWS + 1)
        p3 = (np.sum(r_front >= p_front) + 1) / (N_DRAWS + 1)
        pvals[name] = (p1, p2, p3)
        print(f"{name:<20} {r_ovr.mean():>8.1f} {p1:>7.4f} {r_age.mean():>8.1f} "
              f"{p2:>7.4f} {r_front.mean():>8.2f} {p3:>8.4f}")

    # Fair comparison: random young players, since the method only picks the young.
    p1, _, _ = pvals[f"young (age <= {YOUNG_MAX_AGE})"]
    yes = p1 < 0.05 and p_age <= age[pools[f"young (age <= {YOUNG_MAX_AGE})"]].mean() + 1
    if yes:
        print("\nYes: our picks are much better rated than random young players of "
              "similar age (note: the method uses OVR+ to choose, so this edge is "
              "partly by design).")
    else:
        print("\nNo: our picks do not clearly beat random young players.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
