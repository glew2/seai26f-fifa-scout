"""Step 10: does our scouting method beat picking players at random? (at most 50 oracle labels)

Run the step-1 young-star search on a smaller budget, then spend the rest of the budget
on two things. First, verify any of its 10 picks that are still unlabelled. Second, label
10 players drawn at random from the pool. Then compare the true young-star scores of the
two groups with a one-sided Mann-Whitney test.
"""
import json

import numpy as np
from scipy.stats import mannwhitneyu

from oracle import spent
from step1 import BUDGET, SEED, find_young_stars, scores

K = 10
SEARCH_BUDGET = BUDGET - 2 * K  # leaves room to verify all picks and label a random group


def method_vs_random(k=K, search_budget=SEARCH_BUDGET):
    picks, lab = find_young_stars(k=k, budget=search_budget)
    lab.budget = BUDGET
    rand = [int(i) for i in np.random.default_rng(SEED).choice(1000, k, replace=False)]
    for i in picks + rand:
        lab.get(i)

    P = np.array([lab.y[i] for i in picks])
    R = np.array([lab.y[i] for i in rand])
    # Score both groups against the random (unbiased) sample's spread.
    sp = scores(P[:, 0], P[:, 1], R[:, 0], R[:, 1])
    sr = scores(R[:, 0], R[:, 1], R[:, 0], R[:, 1])
    p = float(mannwhitneyu(sp, sr, alternative="greater").pvalue)
    return picks, rand, P, R, sp, sr, p, lab


if __name__ == "__main__":
    picks, rand, P, R, sp, sr, p, lab = method_vs_random()
    print(f"Labelled {spent()} players ({SEARCH_BUDGET} for the search, the rest to verify picks and a random group).")
    print("Method picks (row | OVR+ | Age- | score):")
    for r, (o, a), s in zip(picks, P, sp):
        print(f"  {r:4d} | {o:5.1f} | {a:4.1f} | {s:+.2f}")
    print("Random picks (row | OVR+ | Age- | score):")
    for r, (o, a), s in zip(rand, R, sr):
        print(f"  {r:4d} | {o:5.1f} | {a:4.1f} | {s:+.2f}")
    print(f"Method: mean OVR {P[:, 0].mean():.1f}, mean Age {P[:, 1].mean():.1f}, mean score {sp.mean():+.2f}")
    print(f"Random: mean OVR {R[:, 0].mean():.1f}, mean Age {R[:, 1].mean():.1f}, mean score {sr.mean():+.2f}")
    print(f"One-sided Mann-Whitney p = {p:.4f}")
    verdict = "yes" if sp.mean() > sr.mean() and p < 0.05 else "no"
    print("Answer:", "Yes, our method finds clearly better young players than random picking."
          if verdict == "yes" else "No clear evidence that our method beats random picking.")
    print(json.dumps({"verdict": verdict, "picks": [int(r) for r in picks]}))
