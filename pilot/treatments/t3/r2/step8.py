import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

ovr = X[:, header.index("OVR+")]
age = X[:, header.index("Age-")]

N_REF, K = 800, 15  # reports on file / shortlist size

# Same recipe as step1/step7: how far OVR sits above what's typical for the age (robust z).
coef = np.polyfit(age[:N_REF], ovr[:N_REF], 2)
res0 = ovr[:N_REF] - np.polyval(coef, age[:N_REF])
med = np.median(res0)
mad = np.median(np.abs(res0 - med)) * 1.4826 or 1.0


def score(o, a):
    return (o - np.polyval(coef, a) - med) / mad


# Shortlist = top K young players already on file (same pick rule as step1).
z0 = score(ovr[:N_REF], age[:N_REF])
young_cut = np.percentile(age[:N_REF], 25)
cand = [i for i in np.argsort(-z0) if age[i] <= young_cut][:K]
short = {int(i): z0[i] for i in cand}  # row -> score

print(f"Shortlist: {K} young players (age <= {young_cut:.0f}), best score {max(short.values()):+.2f}")
print(f"Streaming {len(ovr) - N_REF} new reports. Alert = new report scores above EVERYONE on the shortlist.\n")

alerts = []
for i in range(N_REF, len(ovr)):
    z = score(ovr[i], age[i])
    if z > max(short.values()):
        # also say whether he strictly dominates (>= OVR, <= age) every shortlisted player
        dom = all(ovr[i] >= ovr[j] and age[i] <= age[j] for j in short if j < N_REF) \
            and any(ovr[i] > ovr[j] or age[i] < age[j] for j in short if j < N_REF)
        print(f"ALERT row {i}: OVR {ovr[i]:.0f}, age {age[i]:.0f}, score {z:+.2f} "
              f"(prev best {max(short.values()):+.2f})" + (" - better on both OVR and age than all" if dom else ""))
        alerts.append((i, z))
        # ponytail: new champion joins the shortlist, so the bar rises; no removal of old names.
        short[i] = z

print(f"\n{len(alerts)} alert(s) out of {len(ovr) - N_REF} new reports.")

# self-check: each alert raises the bar
assert all(b[1] > a[1] for a, b in zip(alerts, alerts[1:]))
# ponytail: "beats" = higher age-adjusted score; strict dominance on OVR+age is flagged as a bonus note.
