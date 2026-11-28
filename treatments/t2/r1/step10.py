"""Step 10: does our scouting method beat picking players at random?

Reuses step1's loader, proxy-based labelling and Pareto ranking. The
permutation test uses step3's seeded-random style.

The 50 labels are split into two halves:
  * 25 go to step1's method. It labels the top of the proxy and ranks those
    players by Pareto front on (OVR high, Age low). Its top 10 are "our picks".
  * 25 go to a uniform random sample of all 1,000 players, which is the
    "pick at random" baseline. Overlaps are free, so the total stays <= 50.

Both groups are scored with step1's trade-off, OVR - Age. A one-sided
permutation test then asks whether our 10 picks score higher than random
players.
"""
import json
import random

from oracle import label, spent
from step1 import load, label_candidates, rank, BUDGET

HALF = BUDGET // 2
N_PICKS, N_PERM = 10, 5000


def main():
    rows = load()
    labs = label_candidates(rows, budget=HALF)            # step1's method
    picks = rank(labs)[:N_PICKS]
    rnd = random.Random(0).sample(range(len(rows)), HALF)  # random baseline
    rlabs = {i: label(i) for i in rnd}                     # re-asking is free

    sc = lambda L, i: L[i]["OVR+"] - L[i]["Age-"]
    mine = [sc(labs, i) for i in picks]
    base = [sc(rlabs, i) for i in rnd]
    mean = lambda v: sum(v) / len(v)
    diff = mean(mine) - mean(base)

    rng, pool, hits = random.Random(1), mine + base, 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        if mean(pool[:N_PICKS]) - mean(pool[N_PICKS:]) >= diff:
            hits += 1
    p = (hits + 1) / (N_PERM + 1)

    def show(name, L, ids):
        o = mean([L[i]["OVR+"] for i in ids])
        a = mean([L[i]["Age-"] for i in ids])
        s = mean([sc(L, i) for i in ids])
        print(f"{name:>22} {len(ids):>3} {o:>8.1f} {a:>8.1f} {s:>10.1f}")

    print(f"Labelled {spent()} players ({HALF} by method, {HALF} at random)")
    print(f"{'group':>22} {'n':>3} {'mean OVR':>8} {'mean Age':>8} {'OVR - Age':>10}")
    show("our 10 picks", labs, picks)
    show("random players", rlabs, rnd)
    print(f"Difference in mean OVR - Age: {diff:+.2f}, one-sided permutation p = {p:.4f}")
    yes = diff > 0 and p < 0.05
    print("Answer:", "yes - our method picks clearly better young players than random."
          if yes else "no - no clear evidence that our method beats random picks.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
