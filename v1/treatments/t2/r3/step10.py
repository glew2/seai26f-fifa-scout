"""Step 10: does our scouting method beat just picking players at random?

Method under test: step1.young_gems (young players with the biggest OVR
surplus over the age trend). We compare its 10 picks against many random
10-player picks on the two scout goals: higher OVR+ and lower Age-.
Two baselines: random players from everyone, and random players from the
same young pool (age <= 23), so the win is not just from the age filter.
Verdict "yes" when the method's picks beat at least 95% of random draws
on both goals vs everyone, and on OVR vs the young pool.
"""
import json
import random

from step1 import load, young_gems, OVR, AGE

DRAWS, K, SEED, LEVEL = 5000, 10, 0, 0.95


def mean(xs):
    return sum(xs) / len(xs)


def beat_share(rows, picks, pool, rng):
    """Share of random K-draws from pool that the picks beat on OVR and on age."""
    m_ovr = mean([rows[i][OVR] for i in picks])
    m_age = mean([rows[i][AGE] for i in picks])
    win_ovr = win_age = 0
    for _ in range(DRAWS):
        d = rng.sample(pool, K)
        win_ovr += m_ovr > mean([rows[i][OVR] for i in d])
        win_age += m_age < mean([rows[i][AGE] for i in d])
    ovrs = [rows[i][OVR] for i in pool]
    ages = [rows[i][AGE] for i in pool]
    return win_ovr / DRAWS, win_age / DRAWS, mean(ovrs), mean(ages)


if __name__ == "__main__":
    rows = load()
    picks, _ = young_gems(rows, k=K)
    rng = random.Random(SEED)
    everyone = list(range(len(rows)))
    young = [i for i, r in enumerate(rows) if r[AGE] <= 23]

    m_ovr = mean([rows[i][OVR] for i in picks])
    m_age = mean([rows[i][AGE] for i in picks])
    print(f"Loaded {len(rows)} players. Method: step-1 young gems ({K} picks).")
    print(f"Method picks: mean OVR {m_ovr:.1f}, mean age {m_age:.1f}")
    print(f"Compared with {DRAWS} random draws of {K} players each:")
    print(f"{'baseline':<22} {'pool OVR':>8} {'pool age':>8} {'beats OVR':>10} {'beats age':>10}")
    res = {}
    for name, pool in (("random (everyone)", everyone), ("random (age <= 23)", young)):
        wo, wa, po, pa = beat_share(rows, picks, pool, rng)
        res[name] = (wo, wa)
        print(f"{name:<22} {po:>8.1f} {pa:>8.1f} {wo:>10.1%} {wa:>10.1%}")

    wo_all, wa_all = res["random (everyone)"]
    wo_young, _ = res["random (age <= 23)"]
    yes = wo_all >= LEVEL and wa_all >= LEVEL and wo_young >= LEVEL
    print("Answer:", "Yes - our picks are both better-rated and younger than random picks."
          if yes else "No - our picks do not clearly beat random picks.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))
