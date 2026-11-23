import numpy as np
from scipy.stats import spearmanr
from step1 import load

if __name__ == "__main__":
    cols, data = load()
    o, s, a = cols.index("OVR+"), cols.index("Skill moves"), cols.index("Age-")
    ovr, sk, age = data[:, o], data[:, s], data[:, a]
    assert len(ovr) == len(sk)

    print("Average OVR by skill-move stars:")
    for v in np.unique(sk):
        m = sk == v
        print(f"  {v:.0f} stars: n={m.sum():>3}  avg OVR={ovr[m].mean():.1f}")

    rho, p = spearmanr(sk, ovr)
    print(f"Rank correlation skill moves vs OVR: rho={rho:.2f}, p={p:.2g}")

    # Confounder check: does the link survive after removing age effects from both? (partial correlation)
    res = lambda y: y - np.polyval(np.polyfit(age, y, 2), age)
    rho2, p2 = spearmanr(res(sk), res(ovr))
    print(f"After removing age effects: rho={rho2:.2f}, p={p2:.2g}")

    # Permutation test (no extra assumptions): shuffle skill moves, see how often rho is as big
    rng = np.random.default_rng(0)
    perm = np.array([spearmanr(rng.permutation(sk), ovr)[0] for _ in range(2000)])
    print(f"Permutation p (2000 shuffles): {(np.abs(perm) >= abs(rho)).mean():.4f}")

    print("Verdict:", "yes, more skill moves go with higher ratings" if p < 0.01 and rho > 0 else "no clear link")
    print("Caveat: association only; skill moves may reflect overall talent, not cause it.")
