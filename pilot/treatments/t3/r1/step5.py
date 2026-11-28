import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
YOUNG_AGE, TOP_N, N_PERM = 23, 20, 10000
rng = np.random.default_rng(0)

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)
col = lambda n: X[:, header.index(n)]
ovr, age = col("OVR+"), col("Age-")


def age_resid(v):
    """How far above the age-typical value each player sits (same idea as step 1)."""
    return v - np.polyval(np.polyfit(age, v, 2), age)


# Prospects = the TOP_N young players with the highest OVR relative to their age.
z_ovr = age_resid(ovr)
young = np.where(age <= YOUNG_AGE)[0]
top = young[np.argsort(-z_ovr[young])[:TOP_N]]
rest = np.setdiff1d(np.arange(len(ovr)), top)
rest_young = np.setdiff1d(young, top)


def perm_p(v, pool):
    """P(random TOP_N players from pool average >= our prospects) -- 'did we just get lucky?'"""
    obs = v[top].mean()
    sims = np.array([v[rng.choice(pool, TOP_N, replace=False)].mean() for _ in range(N_PERM)])
    return obs, sims.mean(), (np.sum(sims >= obs) + 1) / (N_PERM + 1)


def boot_ci(v):
    a, b = v[top], v[rest]
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_PERM // 2)]
    return a.mean() - b.mean(), np.percentile(d, [2.5, 97.5])


print(f"{len(ovr)} players, {len(young)} aged <= {YOUNG_AGE}; prospects = top {TOP_N} young by age-adjusted OVR")
print(f"prospects: mean OVR {ovr[top].mean():.1f}, mean age {age[top].mean():.1f} | "
      f"rest: mean OVR {ovr[rest].mean():.1f}, mean age {age[rest].mean():.1f}\n")

# Selection was made on OVR, so an OVR test alone is circular (shown for reference only).
# Fair test: do they also beat chance on ratings NOT used to choose them?
# Use the six face stats (PAC..PHY) and the mean of all skill attributes, adjusted for age.
skills = [i for i, h in enumerate(header) if h not in ("OVR+", "Age-")]
tests = {
    "OVR (circular, reference)": z_ovr,
    "PAC/SHO/PAS/DRI/DEF/PHY avg": age_resid(np.mean([col(n) for n in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")], axis=0)),
    "all skill attrs avg": age_resid(X[:, skills].mean(axis=1)),
}
print(f"{'measure (age-adjusted)':<30}{'prospects':>10}{'chance':>9}{'p vs young':>12}{'p vs all':>10}{'diff 95% CI vs rest':>26}")
for name, v in tests.items():
    obs, ch, p_y = perm_p(v, young)
    _, _, p_a = perm_p(v, np.arange(len(v)))
    d, (lo, hi) = boot_ci(v)
    print(f"{name:<30}{obs:>10.2f}{ch:>9.2f}{p_y:>12.4f}{p_a:>10.4f}{f'{d:+.2f} [{lo:+.2f}, {hi:+.2f}]':>26}")

# Regression to the mean: use half of the skill attributes to pick, the other half to check.
half = rng.permutation(skills)
A, B = half[: len(half) // 2], half[len(half) // 2:]
sel_score = age_resid(X[:, A].mean(axis=1))
pick = young[np.argsort(-sel_score[young])[:TOP_N]]
chk = age_resid(X[:, B].mean(axis=1))
sims = np.array([chk[rng.choice(young, TOP_N, replace=False)].mean() for _ in range(N_PERM)])
p = (np.sum(sims >= chk[pick].mean()) + 1) / (N_PERM + 1)
print(f"\nSplit-half check: picked on half the skills, scored on the other half: "
      f"{chk[pick].mean():+.2f} vs chance {sims.mean():+.2f} (p={p:.4f})")

ok = all(perm_p(v, young)[2] < 0.05 for k, v in tests.items() if "circular" not in k)
print("\nVerdict:", "prospects are genuinely better on independent measures, not just luck." if ok
      else "evidence is weak: part of the edge may be luck / regression to the mean.")
