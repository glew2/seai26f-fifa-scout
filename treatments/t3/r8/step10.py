"""Step 10: does our scouting method beat just picking players at random?

The method is step 1 (find unusually good young players), run unchanged.
The fair rival gets the same effort: check 50 players chosen at random, then
keep the best 10 by the same ranking. The method's first labels are already a
random sample, so they are used to simulate that rival without extra labels.
"Yes" means the method's list is better in at least 95% of the simulations.
"""
import contextlib
import io
import json
from math import comb

import numpy as np

import step1
from oracle import spent

SIMS = 10000
GOOD_SURPLUS = 3.0   # same meaning of "well above typical" as step 4
NEEDED = 0.95
SEED = 10


def run_method():
    """Run step 1 as it is, recording every player it checks, in order."""
    known = {}
    original = step1.buy

    def recording_buy(i, store):
        ok = original(i, store)
        if ok:
            known[i] = store[i]
        return ok

    step1.buy = recording_buy
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            step1.main()
    finally:
        step1.buy = original
    picks = json.loads(out.getvalue().strip().splitlines()[-1])["picks"]
    return known, picks


def main():
    known, picks = run_method()
    ids = list(known)
    sample, targeted = ids[:step1.N_RANDOM], ids[step1.N_RANDOM:]
    baseline = step1.age_baseline(known, sample)

    age = {i: known[i]["Age-"] for i in ids}
    ovr = {i: known[i]["OVR+"] for i in ids}
    surplus = {i: float(ovr[i] - baseline(age[i])) for i in ids}
    young = {i: age[i] <= step1.YOUNG_AGE for i in ids}
    star = {i: young[i] and surplus[i] >= GOOD_SURPLUS for i in ids}
    # what a pick is worth: points above typical, counted only if he is young
    value = {i: max(surplus[i], 0.0) if young[i] else 0.0 for i in ids}

    method_value = float(np.mean([value[i] for i in picks]))
    method_stars = sum(star[i] for i in picks)

    r_age = np.array([age[i] for i in sample])
    r_surplus = np.array([surplus[i] for i in sample])
    r_value = np.array([value[i] for i in sample])
    r_star = np.array([star[i] for i in sample])
    over = np.maximum(r_age - step1.YOUNG_AGE, 0)

    rng = np.random.default_rng(SEED)
    n = len(sample)
    sim_value, sim_stars = np.empty(SIMS), np.empty(SIMS)
    for s in range(SIMS):
        # resample the pool estimate too, since it rests on few players
        world = rng.integers(n, size=n)
        checked = world[rng.integers(n, size=len(ids))]
        # step 1's ranking: young first, then by surplus
        order = np.lexsort((-r_surplus[checked], over[checked]))
        best = checked[order[:len(picks)]]
        sim_value[s] = r_value[best].mean()
        sim_stars[s] = r_star[best].sum()

    wins = float(np.mean(method_value > sim_value))
    verdict = "yes" if wins >= NEEDED else "no"

    print(f"Labelled {spent()} players: {len(sample)} at random, "
          f"{len(targeted)} chosen by the method.")
    print(f"Star = age <= {step1.YOUNG_AGE} and OVR at least {GOOD_SURPLUS:.0f} "
          "above typical for his age.\n")

    print("The method's 10 picks:")
    print(" row  age  OVR  surplus")
    for i in picks:
        print(f"{i:4d} {age[i]:4.0f} {ovr[i]:4.0f} {surplus[i]:+8.1f}")

    print("\nSame effort (check as many players, keep the best 10):")
    print("                             our method   random scouting (95% range)")
    for title, ours, sims in (
            ("points above typical/pick", method_value, sim_value),
            ("stars among the 10", method_stars, sim_stars)):
        low, high = np.percentile(sims, [2.5, 97.5])
        print(f"{title:28s} {ours:10.1f}   {sims.mean():.1f} "
              f"({low:.1f} to {high:.1f})")
    print(f"Our list scored higher in {wins:.0%} of {SIMS} simulated random "
          f"searches (needed: {NEEDED:.0%}).")
    print(f"10 players picked blind, with no checking: about "
          f"{r_value.mean():.1f} points per pick and "
          f"{10 * r_star.mean():.1f} stars.")

    hits_random = sum(star[i] for i in sample)
    hits_target = sum(star[i] for i in targeted)
    total, hits = len(ids), hits_random + hits_target
    m = len(targeted)
    chance = sum(comb(hits, k) * comb(total - hits, m - k)
                 for k in range(hits_target, min(hits, m) + 1)) / comb(total, m)
    print(f"\nStars found per player checked: method's choices {hits_target}/{m}, "
          f"random choices {hits_random}/{len(sample)}.")
    print(f"A gap at least this large would arise by luck with probability "
          f"about {chance:.0%}.")

    if verdict == "yes":
        print("\nAnswer: yes, the method's list is clearly better than random "
              "scouting with the same effort.")
    else:
        print("\nAnswer: no, we cannot show that it beats random scouting with "
              "the same effort.")
        print("That is not proof the two are equal.")
    print(f"Limits: this is one run of the method; random scouting is simulated "
          f"from only {len(sample)} players,")
    print("so it cannot include rare talents they missed; 'typical' OVR is also "
          "estimated from them.")
    print(json.dumps({"verdict": verdict, "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
