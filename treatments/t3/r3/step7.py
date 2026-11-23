import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"


class Screener:
    """Fit once on past players; judge each new report instantly (O(1))."""

    def __init__(self, ovr, age, zcut=2.0):
        keep = np.ones(len(age), bool)
        for _ in range(3):  # same robust age-trend fit as step 1
            self.coef = np.polyfit(age[keep], ovr[keep], 2)
            res = ovr - np.polyval(self.coef, age)
            self.mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
            keep = np.abs(res / self.mad) < 2.5
        self.lo, self.hi = age.min(), age.max()
        self.zcut = zcut
        self.young = np.percentile(age, 40)  # ponytail: same "youngest 40%" as step 1

    def check(self, ovr, age):
        if not (np.isfinite(ovr) and np.isfinite(age)):
            raise ValueError("report needs numeric OVR+ and Age-")
        a = min(max(age, self.lo), self.hi)  # don't extrapolate the quadratic
        exp = np.polyval(self.coef, a)
        z = (ovr - exp) / self.mad
        look = bool(z >= self.zcut)
        if look and age <= self.young:
            why = "young and far above the age trend"
        elif look:
            why = "far above the age trend"
        else:
            why = "in line with age peers" if z > -self.zcut else "below age peers"
        return {"look": look, "z": z, "expected": exp, "why": why}


if __name__ == "__main__":
    with open(PATH, newline="") as f:
        rows = list(csv.reader(f))
    cols = rows[0]
    X = np.array(rows[1:], dtype=float)
    ovr, age = X[:, cols.index("OVR+")], X[:, cols.index("Age-")]

    # Past reports build the baseline; the rest arrive one at a time.
    idx = np.random.RandomState(0).permutation(len(X))
    past, stream = idx[:800], idx[800:]
    s = Screener(ovr[past], age[past])

    print(f"Baseline from {len(past)} players. Streaming {len(stream)} new reports:\n")
    flagged = 0
    for n, i in enumerate(stream, 1):
        r = s.check(ovr[i], age[i])  # answer is available the moment the report arrives
        if r["look"]:
            flagged += 1
            print(f"#{n:>3} row {i:>4}: LOOK CLOSER  age {age[i]:.0f} OVR {ovr[i]:.0f} "
                  f"(expected {r['expected']:.1f}, z {r['z']:+.2f}) - {r['why']}")
    print(f"\n{flagged}/{len(stream)} flagged for a closer look")

    # Self-check: a clear star is flagged, an average player isn't.
    a = 20
    exp = np.polyval(s.coef, a)
    assert s.check(exp + 5 * s.mad, a)["look"] and not s.check(exp, a)["look"]
