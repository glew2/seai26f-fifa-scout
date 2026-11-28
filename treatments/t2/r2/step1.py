"""Step 1: find unusually good young players.

Idea: a player is "unusually good for his age" when his overall rating (OVR+)
is far above what is typical for players of the same age. We fit a simple
age -> OVR baseline (mean OVR per age, smoothed with neighbouring ages), take
each player's surplus over that baseline, scale it by the spread at that age,
and rank the young players (Age <= YOUNG_MAX) by that surplus.
"""
import csv
import json
import statistics

DATA = "../../../data/fifa1000.csv"
YOUNG_MAX = 23  # "young" cutoff (inclusive)


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def age_baseline(rows, window=1):
    """Mean and stdev of OVR for each age, pooled over +/- window years."""
    by_age = {}
    for r in rows:
        by_age.setdefault(int(r["Age-"]), []).append(r["OVR+"])
    base = {}
    for a in by_age:
        pool = [v for b in range(a - window, a + window + 1) for v in by_age.get(b, [])]
        sd = statistics.pstdev(pool) if len(pool) > 1 else 1.0
        base[a] = (statistics.mean(pool), sd or 1.0)
    return base


def young_gems(rows, young_max=YOUNG_MAX, k=10):
    base = age_baseline(rows)
    scored = []
    for i, r in enumerate(rows):
        age = int(r["Age-"])
        if age > young_max:
            continue
        mean, sd = base[age]
        z = (r["OVR+"] - mean) / sd
        scored.append((z, r["OVR+"], -age, i))
    scored.sort(reverse=True)
    return scored[:k]


def main():
    rows = load()
    top = young_gems(rows)
    print(f"Unusually good young players (age <= {YOUNG_MAX}), "
          f"ranked by OVR surplus over same-age peers:")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'z-surplus':>10}")
    for n, (z, ovr, nage, i) in enumerate(top, 1):
        print(f"{n:>4} {i:>5} {-nage:>4} {int(ovr):>4} {z:>10.2f}")
    print(json.dumps({"picks": [i for *_, i in top]}))


if __name__ == "__main__":
    main()
