"""Step 3: do players with more skill moves really have higher ratings?

Idea: group players by their Skill moves level (1-5), show the average OVR+
in each group, and measure the trend with a Spearman rank correlation.
A permutation test (shuffling OVR+) checks whether the trend could be luck.
Verdict is "yes" if the correlation is positive and significant (p < 0.05).
"""
import json

import numpy as np

from step1 import load


def ranks(a):
    """Average ranks (ties share the mean rank), for Spearman correlation."""
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    _, inv = np.unique(a, return_inverse=True)
    sums = np.bincount(inv, weights=r)
    counts = np.bincount(inv)
    return (sums / counts)[inv]


def skill_vs_ovr(header, X, n_perm=5000, seed=0):
    """Return (per-level table, Spearman rho, permutation p-value)."""
    sm = X[:, header.index("Skill moves")]
    ovr = X[:, header.index("OVR+")]
    table = [(int(lv), int((sm == lv).sum()), ovr[sm == lv].mean())
             for lv in np.unique(sm)]

    rs, ro = ranks(sm), ranks(ovr)
    rho = np.corrcoef(rs, ro)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rs, rng.permutation(ro))[0, 1]
                     for _ in range(n_perm)])
    p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1)
    return table, rho, p


def main():
    header, X = load()
    table, rho, p = skill_vs_ovr(header, X)
    print(f"Players: {len(X)}\n")
    print(f"{'skill moves':>11} {'players':>8} {'mean OVR':>9}")
    for lv, n, m in table:
        print(f"{lv:>11} {n:>8} {m:>9.2f}")
    print(f"\nSpearman rank correlation (skill moves vs OVR): {rho:.3f}")
    print(f"Permutation test p-value: {p:.4f}")
    yes = rho > 0 and p < 0.05
    print("Answer:", "Yes - more skill moves goes with higher ratings."
          if yes else "No - no reliable link between skill moves and rating.")
    print("(This is an association, not proof that skill moves cause higher ratings.)")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
