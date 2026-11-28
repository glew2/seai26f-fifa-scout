"""Step 3: do players with more skill moves really have higher ratings?

Approach: reuse step1's loader, then compare OVR+ across skill-move levels.
1. Show mean/median OVR+ per skill-move level (1-5 stars).
2. Measure the rank (Spearman) correlation between skill moves and OVR+.
3. Check it is not chance with a permutation test.
4. Repeat with age-adjusted OVR (step1's residual score), so age cannot explain it.
Verdict "yes" if the correlation is positive and significant (p < 0.05).
"""
import json

import numpy as np

from step1 import load_data, age_adjusted_scores

N_PERM = 2000
ALPHA = 0.05


def ranks(x):
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    sums = np.bincount(inv, weights=r)
    counts = np.bincount(inv)
    return (sums / counts)[inv]


def spearman_perm(x, y, n_perm=N_PERM, seed=0):
    """Spearman rho and two-sided permutation p-value."""
    rx, ry = ranks(x), ranks(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(rng.permutation(rx), ry)[0, 1] for _ in range(n_perm)])
    p = (np.sum(np.abs(perm) >= abs(rho)) + 1) / (n_perm + 1)
    return float(rho), float(p)


def main():
    header, data = load_data()
    sm = data[:, header.index("Skill moves")]
    ovr = data[:, header.index("OVR+")]
    age = data[:, header.index("Age-")]

    print(f"Loaded {len(data)} players.\n")
    print(f"{'Skill moves':>11} {'Players':>8} {'Mean OVR':>9} {'Median OVR':>11}")
    for lvl in np.unique(sm):
        g = ovr[sm == lvl]
        print(f"{int(lvl):>11} {len(g):>8} {g.mean():>9.1f} {np.median(g):>11.1f}")

    rho, p = spearman_perm(sm, ovr)
    print(f"\nSpearman correlation, skill moves vs OVR: rho = {rho:.3f}, p = {p:.4f}")

    adj, _ = age_adjusted_scores(ovr, age)
    rho_a, p_a = spearman_perm(sm, adj)
    print(f"Same, with OVR adjusted for age:          rho = {rho_a:.3f}, p = {p_a:.4f}")

    yes = rho > 0 and p < ALPHA
    if yes:
        print("\nAnswer: yes - players with more skill moves tend to have higher ratings"
              f" (a {'strong' if rho >= 0.5 else 'moderate' if rho >= 0.3 else 'weak'} link).")
    else:
        print("\nAnswer: no - more skill moves do not reliably mean a higher rating.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
