import bisect
import random
import statistics
import time
from collections import Counter

from step1 import load, DATA_PATH, OVR, AGE
from step3 import Ridge, feature_names


class Shortlist:
    """Scout's shortlist with O(log n) 'does this report beat everyone?' checks.

    A report beats a shortlisted player if it is at least as good in rating and
    at least as young, and strictly better in one of them (Pareto dominance).
    It beats the whole shortlist iff
        rating >= best rating on list  AND  age <= youngest age on list
    and it is not an exact tie (same rating and age) with any member.
    Only the extremes and the set of (rating, age) pairs are needed, so each
    incoming report is judged without comparing it to every member.
    """

    def __init__(self):
        self.members = {}      # key -> (score, age)
        self.scores = []       # sorted
        self.ages = []         # sorted
        self.pairs = Counter()

    def __len__(self):
        return len(self.members)

    def add(self, key, score, age):
        if key in self.members:
            self.remove(key)
        self.members[key] = (score, age)
        bisect.insort(self.scores, score)
        bisect.insort(self.ages, age)
        self.pairs[(score, age)] += 1

    def remove(self, key):
        score, age = self.members.pop(key)
        del self.scores[bisect.bisect_left(self.scores, score)]
        del self.ages[bisect.bisect_left(self.ages, age)]
        self.pairs[(score, age)] -= 1
        if not self.pairs[(score, age)]:
            del self.pairs[(score, age)]

    def beats_all(self, score, age):
        if not self.members:
            return False  # nothing to beat: don't raise empty alarms
        return (score >= self.scores[-1] and age <= self.ages[0]
                and (score, age) not in self.pairs)

    def brute_force(self, score, age):
        if not self.members:
            return False
        return all(score >= s and age <= a and (score > s or age < a)
                   for s, a in self.members.values())


class ShortlistMonitor:
    """Feed reports one at a time; get an immediate alert when one beats the
    entire shortlist. Reports need only stats + age (rating is predicted)."""

    def __init__(self, model, shortlist, auto_add=True):
        self.model = model
        self.shortlist = shortlist
        self.auto_add = auto_add

    def submit(self, key, report):
        score = self.model.predict(report)
        age = float(report[AGE])
        alert = self.shortlist.beats_all(score, age)
        if alert and self.auto_add:
            # the new star joins the list, so the bar rises for later reports
            self.shortlist.add(key, score, age)
        return alert, score


def main():
    t0 = time.time()
    players = load(DATA_PATH)
    rng = random.Random(8)
    order = list(range(len(players)))
    rng.shuffle(order)
    stream = [players[i] for i in order]
    warm, incoming = stream[:300], stream[300:]
    print(f"Loaded {len(players)} players; {len(warm)} past reports, "
          f"{len(incoming)} new reports arriving one at a time\n")

    feats = feature_names(players)
    model = Ridge(feats, 10.0).fit(warm)

    # Shortlist: six decent past players (above-median predicted rating)
    scored = sorted(warm, key=lambda p: model.predict(p))
    pool = scored[len(scored) // 2:]
    picks = rng.sample(pool, 6)
    sl = Shortlist()
    print("Shortlist (row, age, predicted rating):")
    for p in picks:
        s = model.predict(p)
        sl.add(p["_id"], s, p[AGE])
        print(f"  row {p['_id']:>4}  age {int(p[AGE])}  pred {s:.1f}")
    print(f"\nBar to beat: rating >= {sl.scores[-1]:.1f} and age <= {int(sl.ages[0])}\n")

    mon = ShortlistMonitor(model, sl, auto_add=True)
    print("Live feed (alerts only; the winner joins the shortlist, raising the bar):")
    lat = []
    mismatches = 0
    alerts = 0
    for k, p in enumerate(incoming):
        report = {f: p[f] for f in feats}
        report[AGE] = p[AGE]
        # cross-check against the slow all-members comparison
        s_pred = model.predict(report)
        expect = sl.brute_force(s_pred, float(p[AGE]))
        t = time.perf_counter()
        alert, s = mon.submit(p["_id"], report)
        lat.append(time.perf_counter() - t)
        if alert != expect:
            mismatches += 1
        if alert:
            alerts += 1
            print(f"  ALERT report #{k + 1}: row {p['_id']} age {int(p[AGE])} "
                  f"pred {s:.1f} (true OVR {int(p[OVR])}) beats all "
                  f"{len(sl) - 1} shortlisted players")

    print(f"\nProcessed {len(incoming)} reports, avg decision time "
          f"{statistics.fmean(lat) * 1000:.3f} ms")
    print(f"Alerts: {alerts}; disagreements with brute-force check: {mismatches}")
    print(f"Shortlist now has {len(sl)} players; bar: rating >= {sl.scores[-1]:.1f}, "
          f"age <= {int(sl.ages[0])}")

    print("\nUsage: mon = ShortlistMonitor(Ridge(feats, 10).fit(past), shortlist); "
          "alert, pred = mon.submit(id, {'Finishing': 80, ..., 'Age-': 19})")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
