import csv
import numpy as np
from scipy.stats import rankdata

PATH = "../../../data/fifa1000.csv"
N_PERM, N_BOOT = 10000, 1000
rng = np.random.default_rng(0)

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)
col = lambda n: X[:, header.index(n)]
ovr, age, sm = col("OVR+"), col("Age-"), col("Skill moves")
n = len(ovr)

print(f"{n} players. OVR by skill-move level (raw):")
print(f"{'skill moves':>11}{'n':>6}{'mean OVR':>10}{'mean age':>10}")
for s in np.unique(sm):
    m = sm == s
    print(f"{s:>11.0f}{m.sum():>6}{ovr[m].mean():>10.1f}{age[m].mean():>10.1f}")


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def spearman_test(a, b):
    """Spearman rho, permutation p-value, bootstrap 95% CI."""
    ra, rb = rankdata(a), rankdata(b)
    r = corr(ra, rb)
    sims = np.array([corr(ra, rng.permutation(rb)) for _ in range(N_PERM)])
    p = (np.sum(np.abs(sims) >= abs(r)) + 1) / (N_PERM + 1)
    idx = rng.integers(0, len(a), (N_BOOT, len(a)))
    ci = np.percentile([corr(rankdata(a[i]), rankdata(b[i])) for i in idx], [2.5, 97.5])
    return r, p, ci


def age_resid(v):
    return v - np.polyval(np.polyfit(age, v, 2), age)


print(f"\n{'comparison':<44}{'rho':>7}{'p':>9}{'95% CI':>18}")
r_raw = spearman_test(sm, ovr)
r_age = spearman_test(age_resid(sm), age_resid(ovr))
for name, (r, p, ci) in {"raw: skill moves vs OVR": r_raw,
                         "age-adjusted (both vs quadratic age)": r_age}.items():
    print(f"{name:<44}{r:>7.2f}{p:>9.4f}{f'[{ci[0]:+.2f}, {ci[1]:+.2f}]':>18}")

# Skill moves is largely a symptom of dribbling/ball-control stats that also drive OVR.
# Fair question: does an extra skill move add rating beyond the other attributes (and age)?
others = [i for i, h in enumerate(header) if h not in ("OVR+", "Skill moves")]
A = np.column_stack([sm, X[:, others], np.ones(n)])


def coef(idx):
    return np.linalg.lstsq(A[idx], ovr[idx], rcond=None)[0][0]


b = coef(np.arange(n))
boots = [coef(rng.integers(0, n, n)) for _ in range(N_BOOT)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"\nControlling for all other attributes + age: each extra skill move = "
      f"{b:+.2f} OVR points [95% CI {lo:+.2f}, {hi:+.2f}]")

print("\nVerdict:", end=" ")
if r_raw[1] < 0.05 and lo > 0:
    print("yes: higher skill moves go with higher ratings, even after controlling for age and other attributes.")
elif r_raw[1] < 0.05:
    print("yes in raw terms (association is real), but it is mostly explained by age and "
          "the underlying attributes; skill moves adds no clear independent rating boost.")
else:
    print("no clear relationship in this data.")
