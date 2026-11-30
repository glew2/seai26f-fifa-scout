"""Step 10: does our scouting method beat just picking players at random?

The 50 labels are shared. Most go to the step 1 method, and the rest buy a uniform
random sample that shows what random picking gets. The method never learns from the
random sample. Two rivals are simulated from that sample:
  A) pick 10 players blind,
  B) buy as many random players as the method bought and keep the best 10 (the fair test).
"""
import json

import numpy as np

import step1
from oracle import label, spent, BudgetSpent

TOTAL = 50
METHOD_LABELS = 34
PICKS = 10
SIMS = 10000
ALPHA = 0.05
SEED = 10


def run_method(X):
    """The step 1 method, unchanged apart from a smaller label budget."""
    step1.BUDGET = METHOD_LABELS
    known = {}
    for i in step1.initial_rows(X):
        if not step1.buy(i, known):
            break
    if known:
        step1.acquire(X, known)
    return known


def random_sample(n_players, rng):
    """Players drawn uniformly from everyone; one the method already bought is free."""
    sample = {}
    size = min(n_players, TOTAL - METHOD_LABELS)
    for i in rng.choice(n_players, size=size, replace=False):
        try:
            sample[int(i)] = label(int(i))
        except BudgetSpent:
            break
    return sample


def score_of(values, reference):
    ovr = np.array([v["OVR+"] for v in values], dtype=float)
    age = np.array([v["Age-"] for v in values], dtype=float)
    return step1.scores(ovr, age, reference)


def simulate(values, draws, rng):
    """Random scouting repeated many times.

    Each round first redraws the population shares of the sampled players (Bayesian
    bootstrap), so that the small size of the random sample counts as doubt.
    Returns the mean score, rating and age of the 10 players kept in each round.
    """
    score, ovr, age = values
    order = np.argsort(-score, kind="stable")
    table = np.column_stack([score, ovr, age])[order]
    out = np.empty((SIMS, 3))
    for r in range(SIMS):
        counts = rng.multinomial(draws, rng.dirichlet(np.ones(len(order))))
        kept = np.diff(np.minimum(np.cumsum(counts), PICKS), prepend=0)
        out[r] = kept @ table / kept.sum()
    return out


def main():
    X = step1.load(step1.DATA)
    rng = np.random.default_rng(SEED)
    known = run_method(X)
    sample = random_sample(len(X), rng)
    if len(known) < PICKS or len(sample) < 5:
        print("Not enough labels available to compare; no improvement has been shown.")
        print(json.dumps({"verdict": "no", "picks": [int(i) for i in known][:PICKS]}))
        return

    # One common scale for both sides.
    reference = {**known, **sample}
    ids = list(known)
    mine = score_of([known[i] for i in ids], reference)
    best = np.argsort(-mine, kind="stable")[:PICKS]
    picks = [int(ids[k]) for k in best]
    my_score = float(mine[best].mean())
    my_ovr = float(np.mean([known[i]["OVR+"] for i in picks]))
    my_age = float(np.mean([known[i]["Age-"] for i in picks]))

    rows = list(sample.values())
    values = (score_of(rows, reference),
              np.array([v["OVR+"] for v in rows], dtype=float),
              np.array([v["Age-"] for v in rows], dtype=float))
    blind = simulate(values, PICKS, rng)
    fair = simulate(values, len(known), rng)

    print(f"Method: {len(known)} labels. Random comparison: {len(sample)} players "
          f"(oracle count in total: {spent()}).")
    print("\nThe method's 10 picks:")
    print(f"{'row':>5} {'OVR':>5} {'age':>4} {'score':>6}")
    for k in best:
        v = known[ids[k]]
        print(f"{ids[k]:>5} {v['OVR+']:>5.0f} {v['Age-']:>4.0f} {mine[k]:>6.3f}")

    print("\nAverage of 10 players (score: 1 = top rating and youngest, 0 = worst):")
    print(f"{'way of picking':<42} {'score':>6} {'OVR':>5} {'age':>5} "
          f"{'random as good':>15}")
    print(f"{'our method':<42} {my_score:>6.3f} {my_ovr:>5.1f} {my_age:>5.1f}")
    chances = []
    for name, sims in (("A) 10 random players", blind),
                       (f"B) best 10 of {len(known)} random players", fair)):
        # Add-one rule: a finite simulation never proves a chance of zero.
        chance = (1 + np.sum(sims[:, 0] >= my_score)) / (SIMS + 1)
        chances.append(float(chance))
        mean = sims.mean(axis=0)
        print(f"{name:<42} {mean[0]:>6.3f} {mean[1]:>5.1f} {mean[2]:>5.1f} "
              f"{chance:>15.1%}")

    bar = float(mine[best].min())
    matching = int(np.sum(values[0] >= bar))
    print(f"\nDirect check: {matching} of {len(rows)} random players are as good as "
          f"the weakest of our 10 picks (score {bar:.3f}).")

    yes = bool(my_score > np.median(fair[:, 0]) and chances[1] < ALPHA)
    print()
    if yes:
        print("Answer: YES. Our picks beat random picking, even when random picking gets "
              "the same number of labels and keeps its best 10.")
    elif chances[0] < ALPHA:
        print("Answer: NO, not shown. We beat 10 blind picks, but not clearly the fair "
              "rival that also buys labels and keeps the best.")
    else:
        print("Answer: NO, not shown. Random picking does about as well too often.")
    print(f"Limits: this is one run of the method with {len(known)} labels, not the full "
          f"{TOTAL} of step 1. The random side is estimated from only {len(rows)} players, "
          "so rare stars may be missing from it.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
