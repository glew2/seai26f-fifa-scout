import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
cols = rows[0]
X = np.array(rows[1:], dtype=float)
ovr = X[:, cols.index("OVR+")]
age = X[:, cols.index("Age-")]

# "Unusually good for their age": OVR far above what the age trend predicts.
# Robust fit (refit after dropping outliers) so stars don't drag the trend up.
keep = np.ones(len(age), bool)
for _ in range(3):
    coef = np.polyfit(age[keep], ovr[keep], 2)
    res = ovr - np.polyval(coef, age)
    mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
    z = res / mad
    keep = np.abs(z) < 2.5

YOUNG = np.percentile(age, 40)  # ponytail: "young" = youngest 40%; tune if scout wants a hard age cap
hits = np.where((age <= YOUNG) & (z >= 2))[0]
hits = hits[np.argsort(-z[hits])]

print(f"{len(X)} players, young = age <= {YOUNG:.0f}, flagged {len(hits)} with z >= 2")
print(f"{'row':>4} {'age':>4} {'OVR':>4} {'expected':>8} {'z':>6}")
for i in hits[:20]:
    print(f"{i:>4} {age[i]:>4.0f} {ovr[i]:>4.0f} {np.polyval(coef, age[i]):>8.1f} {z[i]:>6.2f}")

assert len(hits) == 0 or (age[hits] <= YOUNG).all()
