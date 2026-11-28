"""Step 3: do players with more skill moves really have higher ratings?

Groups players by their Skill moves star rating (1-5), compares mean OVR+
per group, and measures the linear correlation between skill moves and OVR+.
As a robustness check it repeats the correlation on OVR surplus over
same-age peers (reusing step1's age baseline), so age differences between
groups cannot explain the result.
"""
import json
import statistics

from step1 import load, age_baseline

SM, OVR = "Skill moves", "OVR+"
MIN_R = 0.1  # smallest correlation we count as a real (if modest) link


def main():
    rows = load()
    groups = {}
    for r in rows:
        groups.setdefault(int(r[SM]), []).append(r[OVR])

    print("Mean overall rating by skill-moves stars:")
    print(f"{'stars':>5} {'players':>8} {'mean OVR':>9} {'median':>7}")
    for s in sorted(groups):
        g = groups[s]
        print(f"{s:>5} {len(g):>8} {statistics.mean(g):>9.1f} {statistics.median(g):>7.1f}")

    sm = [r[SM] for r in rows]
    r_raw = statistics.correlation(sm, [r[OVR] for r in rows])

    base = age_baseline(rows)
    surplus = [(r[OVR] - base[int(r["Age-"])][0]) / base[int(r["Age-"])][1] for r in rows]
    r_age = statistics.correlation(sm, surplus)

    print(f"\nCorrelation skill moves vs OVR:                    r = {r_raw:.3f}")
    print(f"Correlation skill moves vs OVR surplus (age-fair): r = {r_age:.3f}")

    yes = r_raw > MIN_R and r_age > MIN_R
    print("\nAnswer:", "Yes - players with more skill moves tend to have higher ratings."
          if yes else "No - skill moves show no clear link to higher ratings.")
    print("(Correlation, not cause: skill moves are one part of a player's overall quality.)")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
