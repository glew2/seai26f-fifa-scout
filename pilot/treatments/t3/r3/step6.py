import csv
import numpy as np
from scipy.stats import rankdata  # scipy ships with scikit-learn

PATH = "../../../data/fifa1000.csv"
rng = np.random.RandomState(0)

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
cols = rows[0]
X = np.array(rows[1:], dtype=float)
ovr = X[:, cols.index("OVR+")]
sm = X[:, cols.index("Skill moves")]
n = len(X)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def perm_p(a, b, reps=5000):
    """Two-sided permutation p-value for the correlation of a and b."""
    r = abs(corr(a, b))
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    null = np.abs((a[np.argsort(rng.rand(reps, len(a)), axis=1)] * b).mean(1))
    return (1 + (null >= r - 1e-12).sum()) / (reps + 1)


# 1) Plain look: average OVR at each skill-move level.
print(f"{n} players: OVR by skill moves (1-5 stars)\n")
print(f"{'skill moves':>11} {'players':>7} {'avg OVR':>8}")
for v in np.unique(sm):
    m = sm == v
    print(f"{v:>11.0f} {m.sum():>7} {ovr[m].mean():>8.1f}")

# 2) Strength of the link (rank correlation, since skill moves is a 1-5 scale).
rs, ro = rankdata(sm), rankdata(ovr)
rho = corr(rs, ro)
boot = []
for _ in range(1000):
    i = rng.randint(0, n, n)
    boot.append(corr(rs[i], ro[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
p = perm_p(rs, ro)
print(f"\nSpearman rho = {rho:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={p:.4f}")

# 3) Is it just a proxy for other skills / age? Remove everything else from both sides
# (linear fit on all other stats incl. age) and correlate what's left.
others = [i for i, c in enumerate(cols) if c not in ("OVR+", "Skill moves")]
A = np.column_stack([np.ones(n), X[:, others]])
res = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
pr = corr(res(sm), res(ovr))
pp = perm_p(res(sm), res(ovr))
print(f"After controlling for all other stats and age: partial r = {pr:+.2f}  p={pp:.4f}")

# 4) Verdict
raw = p < 0.05 and rho > 0
print("\nVerdict:", end=" ")
if raw and pp < 0.05 and pr > 0:
    print("yes - more skill moves go with higher ratings, even beyond what other stats explain.")
elif raw:
    print("yes on the surface, but the link is mostly explained by other stats "
          "(skill moves go with good players, they don't add rating on their own).")
else:
    print("no clear link between skill moves and rating in this data.")

assert -1 <= rho <= 1 and 0 < p <= 1 and 0 < pp <= 1
