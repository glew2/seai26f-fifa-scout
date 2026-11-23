import bisect

from step1 import load, PATH, age_adjusted_scores
from step3 import OverallModel, feature_names

LAMBDA = 30.0
HISTORY = 100      # reports used to build the initial shortlist
SHORTLIST_SIZE = 5


def dominates(o1, a1, o2, a2):
    """(o1, a1) is at least as good on both OVR and age, and strictly better on one."""
    return o1 >= o2 and a1 <= a2 and (o1 > o2 or a1 < a2)


class ShortlistMonitor:
    """Watches incoming reports and alerts the moment one beats EVERYONE on the
    shortlist. 'Beats' means: at least as high a rating and at least as young as
    that player, and strictly better on one of the two. Each check is
    O(log n) in the shortlist size, so it is fast on a live stream."""

    def __init__(self, shortlist, model=None, auto_add=True):
        self.model = model
        self.auto_add = auto_add
        self.entries = {}          # label -> (ovr, age)
        self.ovrs = []             # sorted ovr values
        self.ages = []             # sorted ages
        self.pairs = {}            # (ovr, age) -> count, to catch exact ties
        for label, ovr, age in shortlist:
            self.add(label, ovr, age)

    def add(self, label, ovr, age):
        self.entries[label] = (ovr, age)
        bisect.insort(self.ovrs, ovr)
        bisect.insort(self.ages, age)
        self.pairs[(ovr, age)] = self.pairs.get((ovr, age), 0) + 1

    def _resolve(self, report):
        if "Age-" not in report:
            return None, None, "need the player's age to judge"
        age = report["Age-"]
        if "OVR+" in report:
            return report["OVR+"], age, ""
        if self.model is None:
            return None, None, "need the player's OVR to judge"
        full = {f: report.get(f, self.model.means[f]) for f in self.model.feats}
        return self.model.predict(full), age, "OVR estimated from stats"

    def check(self, label, report):
        ovr, age, note = self._resolve(report)
        if ovr is None:
            return {"alert": False, "reason": note, "beaten": 0}
        if not self.entries:
            return {"alert": True, "reason": "shortlist is empty", "beaten": 0,
                    "ovr": ovr, "age": age}
        # Beats everyone <=> OVR >= best on list, age <= youngest on list,
        # and not an exact tie with any member (needs strictness vs each).
        alert = (ovr >= self.ovrs[-1] and age <= self.ages[0]
                 and (ovr, age) not in self.pairs)
        beaten = [n for n, (o, a) in self.entries.items() if dominates(ovr, age, o, a)]
        res = {"alert": alert, "ovr": ovr, "age": age, "beaten": len(beaten),
               "estimated": bool(note), "note": note}
        if alert:
            res["reason"] = (f"beats all {len(self.entries)} shortlisted players "
                             f"(OVR {ovr:.0f} >= best {self.ovrs[-1]:.0f}, "
                             f"age {age:.0f} <= youngest {self.ages[0]:.0f})")
            if self.auto_add:
                self.add(label, ovr, age)   # the bar rises for the next report
        else:
            res["reason"] = f"beats {len(beaten)} of {len(self.entries)} shortlisted players"
        return res


def main():
    players = load(PATH)
    print(f"Loaded {len(players)} players")

    history, stream = players[:HISTORY], players[HISTORY:]
    _, _, _, z = age_adjusted_scores(history)
    chosen = sorted(history, key=lambda p: -z[p["id"]])[:SHORTLIST_SIZE]
    shortlist = [(f"row {p['id']}", p["OVR+"], p["Age-"]) for p in chosen]

    model = OverallModel(history, feature_names(history), LAMBDA)
    mon = ShortlistMonitor(shortlist, model=model)

    print(f"\nShortlist (top {SHORTLIST_SIZE} age-adjusted prospects from the first {HISTORY} reports):")
    for label, o, a in shortlist:
        print(f"  {label:9s} age {a:.0f}  OVR {o:.0f}")

    print(f"\nWatching {len(stream)} incoming reports one at a time...")
    alerts = 0
    for i, p in enumerate(stream):
        r = mon.check(f"row {p['id']}", p)
        if r["alert"]:
            alerts += 1
            print(f"  ALERT report #{i + 1} (row {p['id']}): age {p['Age-']:.0f} "
                  f"OVR {p['OVR+']:.0f} - {r['reason']}")
    print(f"\n{alerts} alert(s) in {len(stream)} reports. "
          f"Each alert's player joined the shortlist, so the bar rises.")
    print(f"Final shortlist size: {len(mon.entries)}")

    print("\nHand-entered reports (checked against the current shortlist, not added):")
    best_o, youngest = mon.ovrs[-1], mon.ages[0]
    mon.auto_add = False
    demos = [
        ("beats everyone", {"Age-": youngest - 1, "OVR+": best_o + 1}),
        ("better but older", {"Age-": youngest + 5, "OVR+": best_o + 5}),
        ("exact tie with a member", {"Age-": mon.entries[shortlist[0][0]][1],
                                     "OVR+": mon.entries[shortlist[0][0]][0]}),
        ("no OVR, strong stats, young",
         {"Age-": youngest - 1, "PAC": 90, "SHO": 85, "PAS": 85, "DRI": 90,
          "DEF": 60, "PHY": 80, "Reactions": 88, "Ball Control": 90, "Composure": 85}),
        ("no age given", {"OVR+": 99}),
    ]
    for label, rep in demos:
        r = mon.check(label, rep)
        flag = "ALERT" if r["alert"] else "no alert"
        extra = f" [{r['note']}]" if r.get("note") else ""
        print(f"  {label}: {flag} - {r['reason']}{extra}")


if __name__ == "__main__":
    main()
