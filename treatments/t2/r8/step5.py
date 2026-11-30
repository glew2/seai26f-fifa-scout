"""Step 5: why are the low-rated players low-rated?"""
import json
import random
import statistics

import step1
import step3
from oracle import label, spent

LOW = 0.25  # "low-rated": the bottom quarter of the labelled players


def main():
    rows, _ = step1.load()
    rng = random.Random(1)

    # Goalkeepers are rated on different skills, so compare outfield players only.
    outfield = [i for i, r in enumerate(rows) if not step3.is_keeper(r)]
    # A random sample, so that it represents the outfield players fairly.
    ovr = {i: label(i)["OVR+"] for i in rng.sample(outfield, step1.BUDGET)}
    ranked = sorted(ovr, key=ovr.get)
    cut = round(LOW * len(ranked))
    low, rest = ranked[:cut], ranked[cut:]

    def mean(name, ids):
        return statistics.mean(float(rows[i][name]) for i in ids)

    # Shortfall of the low group, in standard deviations, so stats are comparable.
    gaps = {}
    for name in rows[0]:
        if name[-1] not in "+-" and not name.startswith("GK "):
            sd = statistics.pstdev(float(rows[i][name]) for i in outfield) or 1
            gaps[name] = (mean(name, rest) - mean(name, low)) / sd
    worst = sorted(gaps, key=gaps.get, reverse=True)[:3]

    print(f"Labelled {spent()} outfield players (goalkeepers excluded).")
    print(f"Low-rated: the bottom {len(low)}, mean OVR "
          f"{statistics.mean(ovr[i] for i in low):.1f}; the other {len(rest)} average "
          f"{statistics.mean(ovr[i] for i in rest):.1f}.\n")
    print(f"{'stat':20} {'low':>6} {'others':>6} {'gap (sd)':>9}")
    for name in sorted(gaps, key=gaps.get, reverse=True)[:8]:
        print(f"{name:20} {mean(name, low):6.1f} {mean(name, rest):6.1f} {gaps[name]:9.2f}")

    print(f"\nThe low-rated players fall furthest behind in: {', '.join(worst)}.")
    print("This is an association in a small sample: close gaps may swap places, "
          "and it does not prove these stats cause the low rating.")
    print(json.dumps({"stats": worst}))


if __name__ == "__main__":
    main()
