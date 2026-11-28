import random
import statistics

from step1 import load, DATA_PATH, dominates, pareto_front, linreg

SEED = 8
HISTORY_FRAC = 0.5   # part of the data used to build the shortlist; the rest is the "live" stream
Z_CUT = 2.0


class ShortlistWatcher:
    """Tells the scout the moment a new report beats EVERY player on the shortlist.

    "Beats" means dominates (step 1): OVR >= and Age <= with at least one strict.
    A report dominates all members iff:
      OVR >= highest shortlist OVR, Age <= youngest shortlist age, and it is not an
      exact (OVR, Age) copy of a member (an exact tie is not a win).
    So each check is O(1) instead of comparing against every member.
    """

    def __init__(self):
        self.members = {}      # label -> (ovr, age)
        self.points = {}       # (ovr, age) -> count, for exact-tie detection
        self.max_ovr = None
        self.min_age = None

    def _refresh(self):
        if self.members:
            self.max_ovr = max(o for o, _ in self.members.values())
            self.min_age = min(a for _, a in self.members.values())
        else:
            self.max_ovr = self.min_age = None

    def add(self, label, ovr, age):
        self.members[label] = (ovr, age)
        self.points[(ovr, age)] = self.points.get((ovr, age), 0) + 1
        if self.max_ovr is None:
            self.max_ovr, self.min_age = ovr, age
        else:
            self.max_ovr = max(self.max_ovr, ovr)
            self.min_age = min(self.min_age, age)

    def remove(self, label):
        p = self.members.pop(label, None)
        if p is None:
            return
        self.points[p] -= 1
        if not self.points[p]:
            del self.points[p]
        self._refresh()

    def check(self, ovr, age):
        """Return (beats_everyone, explanation)."""
        if not self.members:
            return False, "shortlist is empty"
        if (ovr, age) in self.points:
            return False, "exactly ties a shortlisted player"
        if ovr >= self.max_ovr and age <= self.min_age:
            return True, (f"OVR {ovr:.0f} >= best shortlist OVR {self.max_ovr:.0f} and "
                          f"age {age:.0f} <= youngest shortlist age {self.min_age:.0f}")
        gaps = []
        if ovr < self.max_ovr:
            gaps.append(f"{self.max_ovr - ovr:.0f} OVR short of the best")
        if age > self.min_age:
            gaps.append(f"{age - self.min_age:.0f} yr older than the youngest")
        return False, "; ".join(gaps)


def build_shortlist(rows, idxs, oi, ai):
    """Step-1 shortlist from the given players: Pareto-optimal AND young overperformers.
    Falls back to the Pareto front if nobody qualifies."""
    ovr = [rows[i][oi] for i in idxs]
    age = [rows[i][ai] for i in idxs]
    n = len(idxs)
    front = pareto_front([(ovr[k], age[k], k) for k in range(n)])
    front_k = {k for _, _, k in front}
    slope, icpt = linreg(age, ovr)
    resid = [ovr[k] - (slope * age[k] + icpt) for k in range(n)]
    sd = statistics.pstdev(resid) or 1.0
    med = statistics.median(age)
    chosen = [k for k in front_k if age[k] <= med and resid[k] / sd >= Z_CUT]
    basis = "Pareto-optimal and young overperformers (z >= 2)"
    if not chosen:
        chosen = list(front_k)
        basis = "Pareto front (no young overperformers on it)"
    return [idxs[k] for k in sorted(chosen, key=lambda k: (age[k], -ovr[k]))], basis


def main():
    header, rows = load(DATA_PATH)
    oi, ai = header.index("OVR+"), header.index("Age-")
    n = len(rows)
    order = list(range(n))
    random.Random(SEED).shuffle(order)
    cut = int(n * HISTORY_FRAC)
    history, stream = order[:cut], order[cut:]

    short, basis = build_shortlist(rows, history, oi, ai)
    w = ShortlistWatcher()
    for i in short:
        w.add(i + 2, rows[i][oi], rows[i][ai])

    print(f"Shortlist built from {len(history)} earlier reports: {len(short)} players "
          f"({basis})")
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4}")
    for i in short:
        print(f"{i + 2:>5} {rows[i][ai]:>4.0f} {rows[i][oi]:>4.0f}")
    print(f"Bar to beat: OVR >= {w.max_ovr:.0f} AND age <= {w.min_age:.0f} "
          f"(and not an exact copy of a shortlisted player)")

    print()
    print(f"=== Streaming {len(stream)} new scouting reports ===")
    alerts = 0
    mismatches = 0
    near = []
    members_pts = list(w.members.values())
    for t, i in enumerate(stream, 1):
        o, a = rows[i][oi], rows[i][ai]
        hit, why = w.check(o, a)
        brute = all(dominates((o, a), (so, sa)) for so, sa in members_pts)
        if hit != brute:
            mismatches += 1
        if hit:
            alerts += 1
            print(f"  ALERT report #{t} (row {i + 2}): age {a:.0f}, OVR {o:.0f} "
                  f"beats everyone on your shortlist. {why}")
        else:
            near.append((max(0, w.max_ovr - o) + max(0, a - w.min_age), i, why))
    if not alerts:
        print("  No report in this stream beat the whole shortlist.")
        near.sort(key=lambda x: x[0])
        print("  Closest misses:")
        for _, i, why in near[:5]:
            print(f"    row {i + 2}: age {rows[i][ai]:.0f}, OVR {rows[i][oi]:.0f} -> {why}")
    print(f"  Alerts: {alerts}; disagreements with brute-force check: {mismatches}")

    print()
    print("=== Demo with hand-typed reports ===")
    tests = [
        ("Beats the bar by a point of OVR", w.max_ovr + 1, w.min_age),
        ("Matches the bar on both", w.max_ovr, w.min_age),
        ("Better rated but older", w.max_ovr + 3, w.min_age + 2),
        ("Younger but weaker", w.max_ovr - 5, w.min_age - 1),
        ("Same OVR, one year younger", w.max_ovr, w.min_age - 1),
    ]
    for label, o, a in tests:
        hit, why = w.check(o, a)
        print(f"  {label}: age {a:.0f}, OVR {o:.0f} -> "
              f"{'ALERT' if hit else 'no alert'} ({why})")

    print()
    print("=== Changing the shortlist on the fly ===")
    if short:
        top = short[0] + 2
        w.remove(top)
        print(f"  Removed row {top}: new bar is OVR >= {w.max_ovr} and age <= {w.min_age}")
        w.add(top, rows[short[0]][oi], rows[short[0]][ai])
        print(f"  Re-added row {top}: bar is back to OVR >= {w.max_ovr:.0f} "
              f"and age <= {w.min_age:.0f}")

    print()
    print("Use ShortlistWatcher: add(label, ovr, age) / remove(label) to manage the "
          "shortlist, and check(ovr, age) on each new report -> (beats_everyone, why).")


if __name__ == "__main__":
    main()
