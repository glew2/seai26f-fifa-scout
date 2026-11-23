import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

ovr = X[:, header.index("OVR+")]
age = X[:, header.index("Age-")]

# "Reference pool" = reports already on file; the rest arrive one at a time.
N_REF = 800
Z_CUT = 1.5  # robust z of OVR above what's typical for that age

# Fit "typical OVR for this age" once on the reference pool (same recipe as step1).
coef = np.polyfit(age[:N_REF], ovr[:N_REF], 2)
res0 = ovr[:N_REF] - np.polyval(coef, age[:N_REF])
med = np.median(res0)
mad = np.median(np.abs(res0 - med)) * 1.4826 or 1.0
young_cut = np.percentile(age[:N_REF], 50)

# Everything seen so far, used for the "nobody beats him on both OVR and age" check.
seen_ovr, seen_age = list(ovr[:N_REF]), list(age[:N_REF])


def review(o, a):
    """Instant verdict for one new report: (look_closer, reasons, z)."""
    z = (o - np.polyval(coef, a) - med) / mad
    so, sa = np.array(seen_ovr), np.array(seen_age)
    dominated = np.any((so >= o) & (sa <= a) & ((so > o) | (sa < a)))
    reasons = []
    if z >= Z_CUT and a <= young_cut:
        reasons.append(f"OVR {z:.1f} robust-sd above typical for age {a:.0f}")
    if not dominated:
        reasons.append("best OVR-for-age seen so far (Pareto)")
    seen_ovr.append(o)
    seen_age.append(a)
    return bool(reasons), reasons, z


print(f"Reference pool: {N_REF} players. Streaming {len(ovr) - N_REF} new reports one by one.")
print(f"Flag if: young (age <= {young_cut:.0f}) and OVR >= {Z_CUT} robust-sd above age norm, or unbeaten on OVR+age.\n")

flags, zs_all = [], []
for i in range(N_REF, len(ovr)):
    ok, why, z = review(ovr[i], age[i])
    zs_all.append(z)
    if ok:
        flags.append(i)
        print(f"LOOK CLOSER  row {i}: OVR {ovr[i]:.0f}, age {age[i]:.0f} -> " + "; ".join(why))

n_new = len(ovr) - N_REF
print(f"\n{len(flags)} of {n_new} new reports flagged ({len(flags) / n_new:.0%}); the rest can wait.")
zs_all = np.array(zs_all)
fl = np.array(flags) - N_REF
if len(fl):
    print(f"Avg age-adjusted z: flagged {zs_all[fl].mean():+.2f} vs not flagged {np.delete(zs_all, fl).mean():+.2f}")

# self-check: flagged players really are stronger for their age than the unflagged ones
assert len(flags) == 0 or zs_all[fl].mean() > np.delete(zs_all, fl).mean()
# ponytail: age curve fixed from the reference pool; refit periodically (e.g. every 200 reports) if the intake drifts.
