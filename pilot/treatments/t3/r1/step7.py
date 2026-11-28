import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
YOUNG_AGE, Z_MIN, N_REF = 23, 2.0, 800   # same cutoffs as step 1

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)
iO, iA = header.index("OVR+"), header.index("Age-")


class Screener:
    """Fit once on past reports; judge each new report instantly (step 1's age-adjusted OVR z-score)."""

    def __init__(self, ref):
        o, a = ref[:, iO], ref[:, iA]
        self.lo, self.hi = a.min(), a.max()
        self.coef = np.polyfit(a, o, 2)
        r = o - np.polyval(self.coef, a)
        self.med = np.median(r)
        self.sd = 1.4826 * np.median(np.abs(r - self.med)) + 1e-9
        self.ref_ovr, self.ref_age = o, a

    def judge(self, row):
        o, a = row[iO], row[iA]
        # clamp age so the quadratic is not extrapolated beyond the data it was fitted on
        z = (o - np.polyval(self.coef, np.clip(a, self.lo, self.hi)) - self.med) / self.sd
        # Pareto check vs. reference: is anyone at least as good AND at least as young?
        dominated = np.any((self.ref_ovr >= o) & (self.ref_age <= a))
        worth = a <= YOUNG_AGE and z >= Z_MIN
        if worth:
            why = f"age {a:.0f}, OVR {o:.0f} is {z:.1f} robust SDs above the typical OVR for that age"
            why += "" if dominated else "; nobody in our records is both better and younger"
        elif z >= Z_MIN:
            why = f"strong for age ({z:.1f} SD) but age {a:.0f} is over {YOUNG_AGE}"
        else:
            why = f"age {a:.0f}, OVR {o:.0f}: not unusual for age (z {z:.1f})"
        return worth, z, why


if __name__ == "__main__":
    # Demo: learn from the first N_REF players, then feed the rest in one at a time.
    s = Screener(X[:N_REF])
    stream = X[N_REF:]
    flagged = 0
    for n, row in enumerate(stream, start=N_REF):
        worth, z, why = s.judge(row)
        if worth:
            flagged += 1
            print(f"report {n}: LOOK CLOSER - {why}")
    print(f"\n{len(stream)} reports screened one by one, {flagged} flagged "
          f"(young <= {YOUNG_AGE} and z >= {Z_MIN})")
    for n in range(N_REF, N_REF + 3):
        w, z, why = s.judge(X[n])
        print(f"sample report {n}: {'YES' if w else 'no'} - {why}")
