import bisect
import random
import statistics
import time

from step1 import load, DATA_PATH, OVR, AGE
from step3 import Ridge, feature_names

WARMUP = 200
YOUNG_Q = 0.35
Z_CUT = 1.0
TOP_PCT = 0.90


class Scout:
    """Judges each incoming report instantly using only its stats (no OVR needed).

    Worth a closer look if any of:
      * FRONT: no earlier player is at least as young and at least as good
        (by predicted rating) - a best trade-off of rating vs age so far.
      * RISER: young (within the youngest share seen so far) and predicted rating
        clearly above what age alone suggests (z >= Z_CUT).
      * ELITE: predicted rating in the top 10% of all reports seen so far
        and not older than the median age seen.
    State updates in O(1)-ish per report.
    """

    def __init__(self, model):
        self.m = model
        self.scores = []   # sorted predicted ratings
        self.ages = []     # sorted ages
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = self.syy = 0.0
        self.front = []    # (age, score)

    def _resid_z(self, age, s):
        if self.n < 20:
            return 0.0
        mx, my = self.sx / self.n, self.sy / self.n
        cxx = self.sxx - self.n * mx * mx
        cxy = self.sxy - self.n * mx * my
        cyy = self.syy - self.n * my * my
        slope = cxy / cxx if cxx > 1e-9 else 0.0
        sse = max(cyy - slope * cxy, 1e-9)
        sd = (sse / self.n) ** 0.5 or 1.0
        return (s - (my + slope * (age - mx))) / sd

    def _update(self, age, s):
        bisect.insort(self.scores, s)
        if age is not None:
            bisect.insort(self.ages, age)
            self.n += 1
            self.sx += age
            self.sy += s
            self.sxx += age * age
            self.sxy += age * s
            self.syy += s * s
            if not any(a <= age and o >= s for a, o in self.front):
                self.front = [(a, o) for a, o in self.front
                              if not (age <= a and s >= o)] + [(age, s)]

    def assess(self, report, learn=True):
        s = self.m.predict(report)
        age = report.get(AGE)
        age = float(age) if age not in (None, "") else None
        reasons = []
        z = 0.0
        if self.scores:
            pct = bisect.bisect_left(self.scores, s) / len(self.scores)
        else:
            pct = 0.5
        if age is not None and self.n >= 20:
            on_front = not any(a <= age and o >= s for a, o in self.front)
            if on_front:
                reasons.append("best rating-for-age so far")
            z = self._resid_z(age, s)
            cutoff = self.ages[int(len(self.ages) * YOUNG_Q)]
            if age <= cutoff and z >= Z_CUT:
                reasons.append(f"young & {z:+.1f} SD above age norm")
            med = self.ages[len(self.ages) // 2]
            if pct >= TOP_PCT and age <= med:
                reasons.append(f"top {1 - pct:.0%} rating, age <= median")
        elif age is None and len(self.scores) >= 20 and pct >= TOP_PCT:
            reasons.append(f"top {1 - pct:.0%} rating (age unknown)")
        if learn:
            self._update(age, s)
        return {"look": bool(reasons), "pred": s, "z": z, "pct": pct,
                "reasons": reasons}


def main():
    t0 = time.time()
    players = load(DATA_PATH)
    rng = random.Random(11)
    order = list(range(len(players)))
    rng.shuffle(order)
    stream = [players[i] for i in order]
    warm, incoming = stream[:WARMUP], stream[WARMUP:]
    print(f"Loaded {len(players)} players; {len(warm)} past reports for warm-up, "
          f"{len(incoming)} arriving one at a time\n")

    feats = feature_names(players)
    model = Ridge(feats, 10.0).fit(warm)
    scout = Scout(model)
    for p in warm:
        scout.assess(p, learn=True)

    print("Live feed (report has stats + age only; rating hidden from the scout):")
    print(f"{'#':>4} {'row':>5} {'age':>4} {'pred':>6} {'verdict':<8} reason")
    flagged, passed = [], []
    lat = []
    for k, p in enumerate(incoming):
        report = {f: p[f] for f in feats}
        report[AGE] = p[AGE]
        t = time.perf_counter()
        r = scout.assess(report)
        lat.append(time.perf_counter() - t)
        (flagged if r["look"] else passed).append(p)
        if k < 15:
            print(f"{k + 1:>4} {p['_id']:>5} {int(p[AGE]):>4} {r['pred']:>6.1f} "
                  f"{'LOOK' if r['look'] else 'pass':<8} {'; '.join(r['reasons'])}")

    print(f"\nProcessed {len(incoming)} reports, avg decision time "
          f"{statistics.fmean(lat) * 1000:.2f} ms")
    print(f"Flagged for a closer look: {len(flagged)} "
          f"({len(flagged) / len(incoming):.0%})")

    # Check against the real rating, which the scout never saw
    if flagged and passed:
        fo = statistics.fmean(p[OVR] for p in flagged)
        po = statistics.fmean(p[OVR] for p in passed)
        fa = statistics.fmean(p[AGE] for p in flagged)
        pa = statistics.fmean(p[AGE] for p in passed)
        print("\nCheck against true OVR (not used in decisions):")
        print(f"  flagged: avg OVR {fo:.1f}, avg age {fa:.1f}")
        print(f"  passed : avg OVR {po:.1f}, avg age {pa:.1f}")
        ovrs = sorted(p[OVR] for p in incoming)
        top = ovrs[int(len(ovrs) * 0.8)]
        good = [p for p in incoming if p[OVR] >= top and p[AGE] <= 23]
        caught = sum(1 for p in good if p in flagged)
        if good:
            print(f"  strong young players (OVR >= {int(top)}, age <= 23): "
                  f"{caught}/{len(good)} flagged")

    print("\nUsage: scout = Scout(Ridge(feats, 10).fit(past_players)); "
          "scout.assess({'Finishing': 80, ..., 'Age-': 19})")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
