"""Step 10: does our scouting method (step 1) beat just picking players at random? At most 50 labels.

The method starts with random labels and then buys targeted ones. The random labels are an
honest sample of the whole file, so they serve as the comparison at no extra cost.
Two kinds of random picking are compared with the method's 10 picks:
  blind   - take 10 young players at random, without checking their ratings;
  checked - buy 50 random labels and keep the best 10 young players (same budget as ours).
Quality is OVR above similar-aged players, with "typical for the age" taken from the random
sample only, so the method's own model does not mark its own work.
"""
import json

import numpy as np

import step1
from oracle import label, spent

N_PICKS = step1.N_PICKS
YOUNG_AGE = step1.YOUNG_AGE
N_TRIALS = 20000
NEIGHBOURS = 9      # random players of nearest age that define "typical"
CONFIDENCE = 0.95   # share of trials the method must win for a "yes"


def run_method(X):
    """The step 1 method, unchanged, keeping track of which labels were random."""
    n = len(X)
    rng = np.random.default_rng(step1.SEED)
    budget = min(step1.BUDGET, n)
    known = {}
    for i in rng.choice(n, size=min(step1.N_RANDOM, n), replace=False):
        known[int(i)] = label(int(i))
    random_ids = list(known)

    while len(known) < budget:
        ovr, age, spread = step1.estimate(X, known)
        score = ovr + step1.KAPPA * spread - step1.typical_ovr(ovr, age)
        score -= 5.0 * np.maximum(0.0, age - YOUNG_AGE)
        queue = [int(i) for i in np.argsort(-score) if int(i) not in known]
        for i in queue[:min(step1.BATCH, budget - len(known))]:
            known[i] = label(i)

    ovr, age, _ = step1.estimate(X, known)
    gain = ovr - step1.typical_ovr(ovr, age)
    verified = sorted((i for i in known if known[i]["Age-"] <= YOUNG_AGE),
                      key=lambda i: (-gain[i], age[i], i))
    picks = verified[:N_PICKS]
    if len(picks) < N_PICKS:
        others = sorted((i for i in range(n) if i not in known),
                        key=lambda i: (age[i] > YOUNG_AGE, -gain[i]))
        picks += others[:N_PICKS - len(picks)]
    return known, random_ids, picks


def peer_typical(a, ref_age, ref_ovr):
    """Median OVR of the randomly sampled players closest in age."""
    distance = np.abs(ref_age - a)
    limit = np.sort(distance)[min(NEIGHBOURS, len(distance)) - 1]
    return float(np.median(ref_ovr[distance <= limit]))


def main():
    X = step1.load()
    known, random_ids, picks = run_method(X)

    ref_age = np.array([known[i]["Age-"] for i in random_ids])
    ref_ovr = np.array([known[i]["OVR+"] for i in random_ids])

    def above(i):
        return known[i]["OVR+"] - peer_typical(known[i]["Age-"], ref_age, ref_ovr)

    # Only bought (true) values are used to judge the picks.
    checked_picks = [i for i in picks if i in known and known[i]["Age-"] <= YOUNG_AGE]
    sample_gain = np.array([above(i) for i in random_ids])
    sample_young = ref_age <= YOUNG_AGE

    verdict = "no"
    rows_out = []
    wins = {}
    if checked_picks and sample_young.any():
        ours = (np.mean([above(i) for i in checked_picks]),
                np.mean([known[i]["OVR+"] for i in checked_picks]),
                np.mean([known[i]["Age-"] for i in checked_picks]))
        rng = np.random.default_rng(step1.SEED)
        young_ids = np.flatnonzero(sample_young)
        results = {"blind": [], "checked": []}
        for _ in range(N_TRIALS):
            blind = rng.choice(young_ids, size=N_PICKS, replace=True)
            drawn = rng.integers(0, len(random_ids), step1.BUDGET)
            drawn = drawn[sample_young[drawn]]
            best = drawn[np.argsort(-sample_gain[drawn])[:N_PICKS]]
            for name, group in (("blind", blind), ("checked", best)):
                if len(group):
                    results[name].append((sample_gain[group].mean(),
                                          ref_ovr[group].mean(), ref_age[group].mean()))
        rows_out.append(("our method", ours))
        for name, values in results.items():
            values = np.array(values)
            rows_out.append((f"random, {name}", tuple(values.mean(axis=0))))
            wins[name] = float(np.mean(ours[0] > values[:, 0]))
        if len(checked_picks) == N_PICKS and min(wins.values()) >= CONFIDENCE:
            verdict = "yes"

    print(f"Labels bought: {spent()} ({len(random_ids)} random, "
          f"{len(known) - len(random_ids)} targeted).")
    print(f"Goal: young players (age <= {YOUNG_AGE}) rated well above similar-aged players.")
    print(f"\n{'10 picks by':<18} {'above peers':>11} {'mean OVR':>9} {'mean age':>9}")
    for name, (gain, ovr, age) in rows_out:
        print(f"{name:<18} {gain:>+11.1f} {ovr:>9.1f} {age:>9.1f}")
    for name, share in wins.items():
        print(f"Our picks score higher than 'random, {name}' in {share:.1%} of simulated draws.")

    # A direct check that needs no simulation: how often does each kind of label find a good one?
    targeted_ids = [i for i in known if i not in set(random_ids)]
    young_gains = sample_gain[sample_young]
    if len(young_gains):
        bar = float(np.quantile(young_gains, 0.8))
        print(f"\nLabels that found a young player more than {bar:+.1f} above peers:")
        for name, ids in (("random", random_ids), ("targeted", targeted_ids)):
            hits = sum(known[i]["Age-"] <= YOUNG_AGE and above(i) > bar for i in ids)
            print(f"  {name:<9} {hits} of {len(ids)}")

    print(f"\nOur picks (verified {len(checked_picks)} of {len(picks)}): "
          + ", ".join(str(i) for i in picks))
    if verdict == "yes":
        print("Answer: yes, the method's picks clearly beat random picking, even when random "
              "picking gets the same number of labels.")
    else:
        print("Answer: no, this test does not show that the method clearly beats random picking.")
    print(f"Limits: this is one run of the method. Random picking is simulated by resampling "
          f"only {len(random_ids)} random players, so it cannot include rare stars missing from "
          f"that sample. That may flatter our method.")
    print(json.dumps({"verdict": verdict, "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
