import bisect
import random
import statistics

from step1 import load, DATA_PATH, dominates, linreg

SEED = 21
WARMUP = 40          # players needed before the age-trend check is used
Z_CUT = 2.0          # OVR this many residual SDs above the age trend
NEAR_FRONT = 1       # also flag if within this many OVR points of the front at same-or-younger age


class Screener:
    """Judges each new player instantly, using only players seen before."""

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = self.syy = 0.0
        self.ages = []          # sorted, for running median
        self.front = []         # current Pareto front: (ovr, age)

    def _trend(self):
        n = self.n
        mx, my = self.sx / n, self.sy / n
        cxx = self.sxx - n * mx * mx
        cxy = self.sxy - n * mx * my
        cyy = self.syy - n * my * my
        b = cxy / cxx if cxx > 1e-9 else 0.0
        var = max(cyy - b * cxy, 0.0) / n
        return b, my - b * mx, var ** 0.5

    def assess(self, ovr, age):
        """Return (flag, reasons, z) BEFORE learning from this player."""
        reasons = []
        z = None
        p = (ovr, age)
        if not any(dominates(q, p) for q in self.front):
            reasons.append("on the OVR/age frontier")
        elif any(q[1] <= age and q[0] - ovr <= NEAR_FRONT for q in self.front):
            reasons.append("within 1 OVR of frontier")
        if self.n >= WARMUP:
            b, a, sd = self._trend()
            z = (ovr - (a + b * age)) / sd if sd > 0 else 0.0
            med = self.ages[len(self.ages) // 2]
            if z >= Z_CUT and age <= med:
                reasons.append(f"young & OVR {z:.1f} SD above age trend")
        return bool(reasons), reasons, z

    def learn(self, ovr, age):
        self.n += 1
        self.sx += age
        self.sy += ovr
        self.sxx += age * age
        self.sxy += age * ovr
        self.syy += ovr * ovr
        bisect.insort(self.ages, age)
        p = (ovr, age)
        if not any(dominates(q, p) for q in self.front):
            self.front = [q for q in self.front if not dominates(p, q)]
            self.front.append(p)

    def process(self, ovr, age):
        res = self.assess(ovr, age)
        self.learn(ovr, age)
        return res


def main():
    header, rows = load(DATA_PATH)
    oi, ai = header.index("OVR+"), header.index("Age-")
    n = len(rows)
    order = list(range(n))
    random.Random(SEED).shuffle(order)   # reports arrive in arbitrary order

    # Hindsight benchmark (uses all data; the live screener never sees it).
    ovr_all = [r[oi] for r in rows]
    age_all = [r[ai] for r in rows]
    slope, icpt = linreg(age_all, ovr_all)
    res = [ovr_all[i] - (slope * age_all[i] + icpt) for i in range(n)]
    sd = statistics.pstdev(res) or 1.0
    med = statistics.median(age_all)
    truth = {i for i in range(n) if res[i] / sd >= Z_CUT and age_all[i] <= med}

    sc = Screener()
    flagged = []
    print(f"Streaming {n} scouting reports one at a time "
          f"(age-trend check starts after {WARMUP} reports).")
    print()
    print("=== Live verdicts (first 25 reports) ===")
    print(f"{'#':>4} {'Row':>5} {'Age':>4} {'OVR':>4}  Verdict")
    for t, i in enumerate(order, 1):
        flag, reasons, z = sc.process(ovr_all[i], age_all[i])
        if flag:
            flagged.append((t, i))
        if t <= 25:
            v = "LOOK CLOSER: " + "; ".join(reasons) if flag else "pass"
            print(f"{t:>4} {i + 2:>5} {age_all[i]:>4.0f} {ovr_all[i]:>4.0f}  {v}")

    print()
    print("=== Flag rate as the stream grows ===")
    for lo in range(0, n, 200):
        hi = min(lo + 200, n)
        c = sum(1 for t, _ in flagged if lo < t <= hi)
        print(f"  reports {lo + 1:>4}-{hi:>4}: {c:>3} flagged ({100 * c / (hi - lo):.0f}%)")

    fl = {i for _, i in flagged}
    late = [i for t, i in enumerate(order, 1) if t > WARMUP]
    t_late = truth & set(late)
    caught = len(t_late & fl)
    print()
    print("=== Check against hindsight (full-data step-1 style outliers) ===")
    print(f"  Total flagged: {len(fl)} of {n} ({100 * len(fl) / n:.1f}%)")
    print(f"  Hindsight young overperformers after warm-up: {len(t_late)}; "
          f"caught live: {caught} ({100 * caught / max(1, len(t_late)):.0f}%)")
    print(f"  Final frontier size: {len(sc.front)}")

    print()
    print("=== Strongest flagged players in the stream (by age-trend z, hindsight) ===")
    top = sorted(fl, key=lambda i: -res[i])[:8]
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4} {'z':>6}")
    for i in top:
        print(f"{i + 2:>5} {age_all[i]:>4.0f} {ovr_all[i]:>4.0f} {res[i] / sd:>6.2f}")

    print()
    print("Use Screener().process(ovr, age) per new report: returns "
          "(flag, reasons, z) using only earlier players.")


if __name__ == "__main__":
    main()
