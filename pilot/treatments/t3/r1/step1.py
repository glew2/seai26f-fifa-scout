import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
YOUNG_AGE = 23   # "young" cutoff
Z_MIN = 2.0      # "unusual" cutoff, in robust standard deviations

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)
ovr, age = X[:, header.index("OVR+")], X[:, header.index("Age-")]

# Expected OVR for each age, then how far above that each player sits (robust z via MAD).
# Older players are usually rated higher, so a raw OVR ranking would just favour age.
resid = ovr - np.polyval(np.polyfit(age, ovr, 2), age)
z = (resid - np.median(resid)) / (1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9)

# Pareto front: nobody is both at least as good (OVR) and at least as young, and strictly better in one.
pareto = np.array([not np.any((ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i])))
                   for i in range(len(ovr))])

young = age <= YOUNG_AGE
hits = np.where(young & (z >= Z_MIN))[0]
hits = hits[np.argsort(-z[hits])]

print(f"{len(ovr)} players, {young.sum()} aged <= {YOUNG_AGE}, {len(hits)} unusually good (z >= {Z_MIN})")
print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z':>6}  pareto")
for i in hits[:20]:
    print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {z[i]:>6.2f}  {'*' if pareto[i] else ''}")
