"""Step 10: does our scouting method beat just picking players at random?"""
import json
import random

import step1
from oracle import label, spent
from step1 import load, find_young_stars, zscores, pareto_ranks

RANDOM_N = 10   # labels held back from the method to buy a random comparison group
PERMS = 5000


def avg(xs):
    return sum(xs) / len(xs)


def method_vs_random(seed=0):
    _, data = load()
    # Same step-1 method, but with 40 labels so 10 remain for a random baseline
    step1.BUDGET = step1.BUDGET - RANDOM_N
    pick_ids = [p[0] for p in find_young_stars(k=10)]
    rand_ids = random.Random(seed).sample(range(len(data)), RANDOM_N)
    labs = {i: label(i) for i in pick_ids + rand_ids}  # re-asking for picks is free

    both = pick_ids + rand_ids
    pts = [(labs[i]["OVR+"], labs[i]["Age-"]) for i in both]
    zo, za = zscores([p[0] for p in pts]), zscores([p[1] for p in pts])
    score = [o - a for o, a in zip(zo, za)]  # good and young, as in step 1
    n = len(pick_ids)
    obs = avg(score[:n]) - avg(score[n:])

    # One-sided permutation test: are method picks better than random ones?
    rng = random.Random(seed + 1)
    pool, hits = score[:], 0
    for _ in range(PERMS):
        rng.shuffle(pool)
        if avg(pool[:n]) - avg(pool[n:]) >= obs:
            hits += 1
    p = (hits + 1) / (PERMS + 1)

    rank = pareto_ranks(pts)
    front_m = sum(1 for j in range(n) if rank[j] == 0)
    front_r = sum(1 for j in range(n, len(both)) if rank[j] == 0)
    return pick_ids, rand_ids, pts, obs, p, front_m, front_r


if __name__ == "__main__":
    picks, rand, pts, diff, p, fm, fr = method_vs_random()
    n = len(picks)
    print(f"Labelled {spent()} players: method used {step1.BUDGET}, "
          f"plus {RANDOM_N} picked uniformly at random.")
    print(f"{'group':>8} {'mean OVR':>9} {'mean age':>9} {'on joint front':>15}")
    print(f"{'method':>8} {avg([q[0] for q in pts[:n]]):>9.1f} "
          f"{avg([q[1] for q in pts[:n]]):>9.1f} {fm:>15}")
    print(f"{'random':>8} {avg([q[0] for q in pts[n:]]):>9.1f} "
          f"{avg([q[1] for q in pts[n:]]):>9.1f} {fr:>15}")
    print(f"Score gap (z OVR - z age, method minus random) = {diff:.2f}, "
          f"one-sided permutation p = {p:.4f}")
    verdict = "yes" if diff > 0 and p < 0.05 else "no"
    print("Answer:", "Yes, our method finds clearly better young players than random picks."
          if verdict == "yes" else "No clear evidence our method beats random picks.")
    print(json.dumps({"verdict": verdict, "picks": picks}))
