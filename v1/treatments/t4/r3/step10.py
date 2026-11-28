"""Step 10: does our scouting method beat picking players at random?

Approach: reuse step1's method (top 10 "unusually good for their age" young players)
and compare it with many random picks of 10 players.
1. Our picks: step1's find_unusually_good_young.
2. Baselines: 10,000 random sets of 10 players, (a) from all players,
   (b) from young players only (age <= 23), so youth alone cannot explain a win.
3. Judge on the scout's two goals: mean OVR+ (higher is better), mean Age- (lower
   is better), and how many picks sit on step7's OVR/age trade-off front.
4. p-value = share of random sets at least as good as ours.
Verdict "yes" if ours beats random young picks on mean OVR (p < 0.05) and is
no older on average than random picks from all players.
"""
import json

import numpy as np

from step1 import load_data, find_unusually_good_young, YOUNG_MAX_AGE
from step7 import pareto_front

N_DRAWS = 10000
ALPHA = 0.05


def random_sets(pool, k, n=N_DRAWS, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(pool, k, replace=False) for _ in range(n)])


def main():
    header, data = load_data()
    ovr = data[:, header.index("OVR+")]
    age = data[:, header.index("Age-")]
    picks = [p[0] for p in find_unusually_good_young(header, data)]
    k = len(picks)
    on_front = np.zeros(len(data), bool)
    on_front[pareto_front(ovr, age)] = True

    ours = (ovr[picks].mean(), age[picks].mean(), on_front[picks].sum())
    print(f"Loaded {len(data)} players. Our method picks {k}: {picks}")
    print(f"Ours: mean OVR {ours[0]:.1f}, mean age {ours[1]:.1f}, "
          f"{ours[2]} on trade-off front.\n")
    print(f"{'Random pool':>14} {'Mean OVR':>9} {'Mean age':>9} {'Front':>6} "
          f"{'p(OVR)':>8} {'p(age)':>8}")

    pools = {"all players": np.arange(len(data)),
             f"age <= {YOUNG_MAX_AGE}": np.where(age <= YOUNG_MAX_AGE)[0]}
    res = {}
    for name, pool in pools.items():
        sets = random_sets(pool, k)
        m_ovr, m_age = ovr[sets].mean(1), age[sets].mean(1)
        front = on_front[sets].sum(1)
        p_ovr = (np.sum(m_ovr >= ours[0]) + 1) / (N_DRAWS + 1)
        p_age = (np.sum(m_age <= ours[1]) + 1) / (N_DRAWS + 1)
        res[name] = (m_ovr.mean(), m_age.mean(), p_ovr, p_age)
        print(f"{name:>14} {m_ovr.mean():>9.1f} {m_age.mean():>9.1f} {front.mean():>6.2f} "
              f"{p_ovr:>8.4f} {p_age:>8.4f}")

    young = res[f"age <= {YOUNG_MAX_AGE}"]
    allp = res["all players"]
    yes = young[2] < ALPHA and ours[1] <= allp[1]
    print(f"\n(p = share of {N_DRAWS} random sets at least as good as ours.)")
    if yes:
        print(f"Answer: yes - our picks are {ours[0] - young[0]:+.1f} OVR better than random "
              f"young players and {allp[1] - ours[1]:.1f} years younger than random players.")
    else:
        print("Answer: no - our picks are not reliably better than random picks.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
