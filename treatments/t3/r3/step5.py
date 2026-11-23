import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
rng = np.random.RandomState(0)

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
cols = rows[0]
X = np.array(rows[1:], dtype=float)
ovr, age = X[:, cols.index("OVR+")], X[:, cols.index("Age-")]
n = len(X)

# --- Same "top young prospect" definition as step 1 (robust age-trend fit) ---
keep = np.ones(n, bool)
for _ in range(3):
    coef = np.polyfit(age[keep], ovr[keep], 2)
    res = ovr - np.polyval(coef, age)
    mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
    z = res / mad
    keep = np.abs(z) < 2.5
young = age <= np.percentile(age, 40)
prospect = young & (z >= 2)

# Skill score independent of OVR/Age: mean standardized value of the 41 detailed stats.
skills = [i for i, c in enumerate(cols) if c not in ("OVR+", "Age-")]
S = (X[:, skills] - X[:, skills].mean(0)) / X[:, skills].std(0)


def perm_test(score, grp, reps=10000, pool=None):
    """Mean(score) gap grp vs the rest of pool; permutation p (one-sided) + bootstrap 95% CI."""
    pool = np.ones(n, bool) if pool is None else pool
    s, g = score[pool], grp[pool]
    gap = s[g].mean() - s[~g].mean()
    k = g.sum()
    idx = np.argsort(rng.rand(reps, len(s)), axis=1)[:, :k]  # random groups of same size
    null = s[idx].mean(1) - (s.sum() - s[idx].sum(1)) / (len(s) - k)
    p = (1 + (null >= gap).sum()) / (reps + 1)
    a, b = s[g], s[~g]
    boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)]
    return gap, p, np.percentile(boot, [2.5, 97.5]), gap / s.std()


print(f"{n} players; {prospect.sum()} top young prospects (age <= {age[young].max():.0f}, OVR z >= 2)\n")

# Test 1: on OVR, vs everyone else and vs other young players.
# (Selected on OVR, so this only shows the size of the gap, not whether it's luck.)
for label, pool in (("all others", None), ("other young players", young)):
    gap, p, ci, d = perm_test(ovr, prospect, pool=pool)
    print(f"OVR gap vs {label:<20}: {gap:+.1f}  95% CI [{ci[0]:+.1f}, {ci[1]:+.1f}]  effect {d:.2f} SD  p={p:.4f}")

# Test 2: the luck check. Skill stats weren't used to pick them; if OVR were a fluke
# of noise, prospects would look ordinary on the detailed skills.
sk = S.mean(1)
gap, p, ci, d = perm_test(sk, prospect)
print(f"\nAvg detailed-skill z (not used for selection): prospects {sk[prospect].mean():+.2f} "
      f"vs rest {sk[~prospect].mean():+.2f}")
print(f"  gap {gap:+.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]  effect {d:.2f} SD  p={p:.4f}")

# Test 3: split-half replication. Pick top young players using one random half of the skills,
# then measure them on the other half. Repeats show whether the edge holds on fresh evidence.
ps, gaps = [], []
for _ in range(20):
    perm = rng.permutation(S.shape[1])
    a, b = S[:, perm[:S.shape[1] // 2]].mean(1), S[:, perm[S.shape[1] // 2:]].mean(1)
    cut = np.sort(a[young])[::-1][prospect.sum() - 1]
    sel = young & (a >= cut)
    g, p, _, _ = perm_test(b, sel, reps=2000)
    gaps.append(g); ps.append(p)
print(f"\nSplit-half replication (20 random splits): selected on half the skills, scored on the other half")
print(f"  mean held-out gap {np.mean(gaps):+.2f} SD-units; significant (p<0.05) in {sum(p < .05 for p in ps)}/20 splits")

real = p < 0.05 and np.mean(gaps) > 0
print("\nVerdict:", "prospects are genuinely better, not just lucky." if real
      else "evidence is weak; the edge may be partly luck.")

assert prospect.sum() > 0 and 0 < p <= 1
