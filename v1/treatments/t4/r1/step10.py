"""Step 10: does our scouting method beat picking players at random?

Idea (reuses step 1): our method is step 1's top-10 "unusually good young
players". Random scouting draws 10 players at random from the same young
pool (age <= the youngest-quarter cut-off), so both face the same age limit.
We compare the mean OVR+ of our 10 picks with 10,000 random draws. The
p-value is the share of random draws that do at least as well. Verdict is
"yes" if our picks beat the random average and p < 0.05.
"""
import json

import numpy as np

from step1 import load, unusually_good_young


def vs_random(header, X, k=10, n_draws=10000, seed=0):
    """Return (picks, our mean OVR, random means, p-value, young pool, max_age)."""
    picks, _, age, ovr, max_age = unusually_good_young(header, X, k=k)
    young = np.where(age <= max_age)[0]
    ours = ovr[picks].mean()
    rng = np.random.default_rng(seed)
    rand = np.array([ovr[rng.choice(young, k, replace=False)].mean()
                     for _ in range(n_draws)])
    p = (np.sum(rand >= ours) + 1) / (n_draws + 1)
    return picks, ours, rand, p, young, max_age


def main():
    header, X = load()
    picks, ours, rand, p, young, max_age = vs_random(header, X)
    age = X[:, header.index("Age-")]
    print(f"Players: {len(X)}; young pool (age <= {max_age:.0f}): {len(young)}")
    print(f"Our 10 picks (step 1): {picks}")
    print(f"  mean OVR {ours:.2f}, mean age {age[picks].mean():.1f}")
    print(f"Random 10 young players ({len(rand)} draws):")
    print(f"  mean OVR {rand.mean():.2f} "
          f"(95% of draws between {np.percentile(rand, 2.5):.2f} "
          f"and {np.percentile(rand, 97.5):.2f})")
    print(f"  best random draw: {rand.max():.2f}")
    print(f"Share of random draws as good as ours (p-value): {p:.4f}")
    yes = ours > rand.mean() and p < 0.05
    print("Answer:", "Yes - our picks are clearly better than random young players."
          if yes else "No - our picks are not reliably better than random.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
