"""Step 3: do players with more skill moves really have higher ratings?

Approach: compare mean OVR+ across skill-move levels, then measure the
rank (Spearman) correlation between skill moves and OVR+, with a
permutation test for significance. We also repeat it on the age-adjusted
rating from step 1, so age cannot explain the link.
"""
import json

import numpy as np

from step1 import load, unusually_good_young


def ranks(v):
    """Average ranks, with ties sharing the same rank."""
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for u in np.unique(v):
        m = v == u
        r[m] = r[m].mean()
    return r


def spearman_perm(x, y, n_perm=5000, seed=0):
    """Spearman correlation and a two-sided permutation p-value."""
    rx, ry = ranks(x), ranks(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    perms = np.array([np.corrcoef(rng.permutation(rx), ry)[0, 1]
                      for _ in range(n_perm)])
    p = (np.sum(np.abs(perms) >= abs(rho)) + 1) / (n_perm + 1)
    return rho, p


def main():
    header, X = load()
    sm = X[:, header.index("Skill moves")]
    ovr = X[:, header.index("OVR+")]
    # Reuse step 1 to get the rating relative to what is expected for the age.
    _, _, _, _, z = unusually_good_young(header, X)

    print("Mean OVR+ by number of skill moves:")
    print(f"{'skill':>5} {'players':>7} {'mean OVR':>8} {'age-adj z':>9}")
    for s in np.unique(sm):
        m = sm == s
        print(f"{s:>5.0f} {m.sum():>7} {ovr[m].mean():>8.1f} {z[m].mean():>9.2f}")

    rho, p = spearman_perm(sm, ovr)
    rho_z, p_z = spearman_perm(sm, z)
    print(f"\nSpearman rho (skill moves vs OVR+):          {rho:+.3f}  (p = {p:.4f})")
    print(f"Spearman rho (skill moves vs age-adj. OVR+): {rho_z:+.3f}  (p = {p_z:.4f})")

    yes = rho > 0 and p < 0.05
    if yes:
        print("\nYes: players with more skill moves tend to have higher ratings "
              "(a real but not causal link; correlation is not causation).")
    else:
        print("\nNo: there is no clear positive link between skill moves and rating.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
