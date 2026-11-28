import bisect
import math

from step1 import load, PATH, find_unusually_good_young
from step3 import OverallModel, feature_names

WARMUP = 300       # reports used as the initial reference history
Z_MIN = 1.5        # unusually good for his age
Z_SOFT = 1.0       # lower bar if also on the Pareto front
YOUNG_Q = 0.5      # "young" = at or below this quantile of ages seen so far
LAMBDA = 30.0


class OnlineScout:
    """Judges each incoming report immediately, using only players seen before it."""

    def __init__(self, history):
        self.model = OverallModel(history, feature_names(history), LAMBDA)
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = self.syy = 0.0
        self.ages = []
        self.seen = []  # (ovr, age) pairs for dominance checks
        for p in history:
            self._add(p["OVR+"], p["Age-"])

    def _add(self, ovr, age):
        self.n += 1
        self.sx += age
        self.sy += ovr
        self.sxx += age * age
        self.sxy += age * ovr
        self.syy += ovr * ovr
        bisect.insort(self.ages, age)
        self.seen.append((ovr, age))

    def _trend(self):
        n = self.n
        mx, my = self.sx / n, self.sy / n
        cxx = self.sxx - n * mx * mx
        cxy = self.sxy - n * mx * my
        cyy = self.syy - n * my * my
        b = cxy / cxx if cxx > 1e-9 else 0.0
        a = my - b * mx
        sse = max(cyy - b * cxy, 0.0)
        sd = math.sqrt(sse / max(n - 1, 1)) or 1.0
        return a, b, sd

    def _dominated(self, ovr, age):
        for o, g in self.seen:
            if o >= ovr and g <= age and (o > ovr or g < age):
                return True
        return False

    def assess(self, report, learn=True):
        if "Age-" not in report:
            return {"look": False, "verdict": "Need the player's age to judge", "z": None,
                    "reasons": [], "ovr": None, "estimated": False}
        age = report["Age-"]
        estimated = "OVR+" not in report
        if estimated:
            full = {f: report.get(f, self.model.means[f]) for f in self.model.feats}
            ovr = self.model.predict(full)
        else:
            ovr = report["OVR+"]

        a, b, sd = self._trend()
        z = (ovr - (a + b * age)) / sd
        age_cut = self.ages[min(int(len(self.ages) * YOUNG_Q), len(self.ages) - 1)]
        young = age <= age_cut
        front = not self._dominated(ovr, age)

        reasons = []
        if z >= Z_MIN:
            reasons.append(f"rating {z:+.1f} sd above the norm for age {age:.0f}")
        if front:
            reasons.append("nobody seen so far is both better and younger/equal")
        look = (young and z >= Z_MIN) or (young and front and z >= Z_SOFT) \
            or (front and z >= Z_MIN + 0.5)
        if look:
            verdict = "WORTH A CLOSER LOOK"
        elif z >= Z_SOFT:
            verdict = "borderline - keep on watch list"
        else:
            verdict = "no"
        if estimated:
            verdict += " (OVR estimated from stats)"
        if learn:
            self._add(ovr, age)
        return {"look": look, "verdict": verdict, "z": z, "reasons": reasons,
                "ovr": ovr, "estimated": estimated}


def main():
    players = load(PATH)
    print(f"Loaded {len(players)} players")
    history, stream = players[:WARMUP], players[WARMUP:]
    scout = OnlineScout(history)
    print(f"Warm-up on first {len(history)} reports; now judging {len(stream)} reports one at a time.\n")

    flagged, results = [], {}
    for i, p in enumerate(stream):
        r = scout.assess(p)
        results[p["id"]] = r
        if r["look"]:
            flagged.append(p)
            if len(flagged) <= 15:
                print(f"  report #{i + 1:3d} (row {p['id']:4d}) age {p['Age-']:.0f} OVR {p['OVR+']:.0f} "
                      f"z {r['z']:+.2f} -> {r['verdict']}")
                for why in r["reasons"]:
                    print(f"        - {why}")

    print(f"\nFlagged {len(flagged)} of {len(stream)} reports "
          f"({100 * len(flagged) / len(stream):.1f}%).")
    if flagged:
        rest = [p for p in stream if not results[p["id"]]["look"]]
        avg = lambda v, k: sum(p[k] for p in v) / len(v)
        print(f"  flagged: avg OVR {avg(flagged, 'OVR+'):.1f}, avg age {avg(flagged, 'Age-'):.1f}")
        if rest:
            print(f"  others : avg OVR {avg(rest, 'OVR+'):.1f}, avg age {avg(rest, 'Age-'):.1f}")

    # Compare with the hindsight (whole-dataset) batch answer from step 1
    batch, _, _, _ = find_unusually_good_young(players)
    batch_ids = {p["id"] for p in batch if p["id"] >= WARMUP}
    got = {p["id"] for p in flagged}
    if batch_ids:
        print(f"  of {len(batch_ids)} players the full-data batch method picks in this stretch, "
              f"the live check caught {len(batch_ids & got)}")

    print("\nHand-entered reports:")
    demos = [
        ("17-year-old, OVR 78", {"Age-": 17, "OVR+": 78}),
        ("34-year-old, OVR 78", {"Age-": 34, "OVR+": 78}),
        ("19-year-old, OVR 55", {"Age-": 19, "OVR+": 55}),
        ("18-year-old, no OVR, strong stats",
         {"Age-": 18, "PAC": 85, "SHO": 78, "PAS": 76, "DRI": 84, "DEF": 55, "PHY": 72,
          "Reactions": 80, "Ball Control": 82, "Composure": 78}),
        ("no age given", {"OVR+": 80}),
    ]
    for label, rep in demos:
        r = scout.assess(rep, learn=False)
        zs = f"z {r['z']:+.2f}" if r["z"] is not None else "z n/a"
        print(f"  {label}: {r['verdict']} ({zs})")


if __name__ == "__main__":
    main()
