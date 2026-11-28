import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

ovr = X[:, header.index("OVR+")]
age = X[:, header.index("Age-")]
n = len(ovr)

# 1) Pareto front: nobody is both at least as good AND at least as young, with one strictly better.
pareto = [
    i for i in range(n)
    if not np.any((ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i])))
]

# 2) "Unusual" = OVR far above what's typical for that age (robust z of residual from a
#    quadratic OVR~age fit), restricted to young players (age <= 25th percentile).
coef = np.polyfit(age, ovr, 2)
res = ovr - np.polyval(coef, age)
mad = np.median(np.abs(res - np.median(res))) * 1.4826 or 1.0
z = (res - np.median(res)) / mad
young = age <= np.percentile(age, 25)
# ponytail: quadratic age curve + MAD z; swap for a GBM/quantile model if the curve is non-smooth.
top = [i for i in np.argsort(-z) if young[i]][:15]


def show(idx, title):
    print(f"\n{title}")
    print(f"{'row':>5} {'OVR':>5} {'Age':>4} {'z':>6}")
    for i in idx:
        print(f"{i:>5} {ovr[i]:>5.0f} {age[i]:>4.0f} {z[i]:>6.2f}")


print(f"{n} players; young = age <= {np.percentile(age, 25):.0f}")
show(sorted(pareto, key=lambda i: age[i]), "Pareto-optimal (best OVR for their age or younger)")
show(top, "Top 15 young players by OVR above age-expected (robust z)")

# self-check: every Pareto player must be undominated; top picks must be young
assert all(young[i] for i in top)
assert all(not np.any((ovr > ovr[i]) & (age <= age[i])) for i in pareto)
