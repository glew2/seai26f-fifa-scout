import csv
import numpy as np
from scipy.stats import rankdata

PATH = "../../../data/fifa1000.csv"
with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

ovr = X[:, header.index("OVR+")]
age = X[:, header.index("Age-")]
sm = X[:, header.index("Skill moves")]
n = len(ovr)
rng = np.random.default_rng(0)


def spearman(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def age_adjusted_slope(y, s, a):
    """OVR points per extra skill move, holding age fixed (OLS with quadratic age)."""
    A = np.column_stack([np.ones_like(a), s, a, a ** 2])
    return np.linalg.lstsq(A, y, rcond=None)[0][1]


# 1) Raw picture: average rating per skill-move level
print(f"{n} players")
print(f"{'skill moves':>11} {'n':>5} {'avg OVR':>8} {'avg age':>8}")
for s in np.unique(sm):
    m = sm == s
    print(f"{s:>11.0f} {m.sum():>5} {ovr[m].mean():>8.1f} {age[m].mean():>8.1f}")

# 2) Raw association + permutation p + bootstrap CI
rho = spearman(sm, ovr)
NP = 5000
null = np.array([spearman(sm, rng.permutation(ovr)) for _ in range(NP)])
p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (NP + 1)
boot = []
for _ in range(1000):
    i = rng.integers(0, n, n)
    boot.append(spearman(sm[i], ovr[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\nRaw rank correlation skill moves vs OVR: {rho:+.2f}  95% CI [{lo:+.2f},{hi:+.2f}]  permutation p={p:.4f}")

# 3) Age could confuse it (older players may have both more tricks and higher OVR): adjust for it
slope = age_adjusted_slope(ovr, sm, age)
bs = []
for _ in range(1000):
    i = rng.integers(0, n, n)
    bs.append(age_adjusted_slope(ovr[i], sm[i], age[i]))
slo, shi = np.percentile(bs, [2.5, 97.5])
raw_slope = np.polyfit(sm, ovr, 1)[0]
print(f"Raw slope: {raw_slope:+.2f} OVR per extra skill move")
print(f"Age-adjusted slope: {slope:+.2f} OVR per extra skill move  95% CI [{slo:+.2f},{shi:+.2f}]")

# 4) Within-level check: is the ordering consistent among same-age-band players?
bands = np.digitize(age, np.percentile(age, [33, 67]))
diffs = []
for b in range(3):
    m = bands == b
    hi_m, lo_m = m & (sm >= 3), m & (sm <= 2)
    if hi_m.sum() > 5 and lo_m.sum() > 5:
        d = ovr[hi_m].mean() - ovr[lo_m].mean()
        diffs.append(d)
        print(f"Age band {b + 1}: skill>=3 minus skill<=2 avg OVR = {d:+.1f} ({hi_m.sum()} vs {lo_m.sum()} players)")

verdict = ("YES: more skill moves go with higher ratings"
           if p < 0.01 and slo > 0 else "NOT CLEAR: no reliable link")
print(f"\nVerdict: {verdict} (association only; skill moves don't necessarily cause higher OVR).")

# self-check
assert -1 <= rho <= 1 and 0 < p <= 1 and lo <= rho <= hi
# ponytail: quadratic age adjustment only; add dribbling/pace controls if scouts ask what drives it.
