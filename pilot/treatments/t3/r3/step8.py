import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"


class Shortlist:
    """Holds the scout's shortlist; each new report is judged the moment it arrives."""

    def __init__(self, ovr, age):
        self.ovr, self.age = np.asarray(ovr, float), np.asarray(age, float)
        if len(self.ovr) == 0:
            raise ValueError("shortlist is empty")

    def beats_all(self, ovr, age):
        """True if the report is at least as good on both goals (higher OVR+, lower Age-)
        as every shortlisted player, and strictly better than each on at least one.
        ponytail: O(shortlist size) per report; shortlists are small. Strict-on-OVR-only
        would be a one-line change if the scout doesn't care about age."""
        if not (np.isfinite(ovr) and np.isfinite(age)):
            raise ValueError("report needs numeric OVR+ and Age-")
        ge = (ovr >= self.ovr) & (age <= self.age)
        gt = (ovr > self.ovr) | (age < self.age)
        return bool((ge & gt).all())


if __name__ == "__main__":
    with open(PATH, newline="") as f:
        rows = list(csv.reader(f))
    cols = rows[0]
    X = np.array(rows[1:], dtype=float)
    ovr, age = X[:, cols.index("OVR+")], X[:, cols.index("Age-")]

    # Demo: a shortlist of 3 earlier players; the other reports arrive one at a time.
    idx = np.random.RandomState(1).permutation(len(X))
    short, stream = idx[:3], idx[3:]
    sl = Shortlist(ovr[short], age[short])
    print("Shortlist:", ", ".join(f"row {i} (OVR {ovr[i]:.0f}, age {age[i]:.0f})" for i in short))
    print(f"Streaming {len(stream)} new reports...\n")

    hits = 0
    for n, i in enumerate(stream, 1):
        if sl.beats_all(ovr[i], age[i]):
            hits += 1
            print(f"#{n:>3} row {i:>4}: BEATS YOUR WHOLE SHORTLIST  OVR {ovr[i]:.0f}, age {age[i]:.0f}")
    print(f"\n{hits}/{len(stream)} reports beat everyone on the shortlist")

    # Self-check: clear winner alerts; a report worse/older on one side or tied doesn't.
    t = Shortlist([70, 75], [25, 22])
    assert t.beats_all(80, 20) and not t.beats_all(80, 23) and not t.beats_all(75, 22)
