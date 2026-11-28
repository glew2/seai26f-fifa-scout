import random
import statistics

from step1 import load, residual_scores


def perm_p(x, y, n_perm=2000, seed=0):
    """Two-sided permutation p-value for the Pearson correlation of x and y."""
    rng = random.Random(seed)
    obs = abs(statistics.correlation(x, y))
    y = list(y)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(y)
        if abs(statistics.correlation(x, y)) >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def main():
    header, rows = load()
    ovr_i, age_i, sm_i = header.index("OVR+"), header.index("Age-"), header.index("Skill moves")
    sm = [r[sm_i] for r in rows]
    ovr = [r[ovr_i] for r in rows]

    print("Average OVR by number of skill moves (stars):")
    for s in sorted(set(sm)):
        g = [r for r in rows if r[sm_i] == s]
        print(f"  {s:.0f} skill moves: {len(g):4d} players, mean OVR {statistics.fmean(r[ovr_i] for r in g):.1f}, "
              f"mean age {statistics.fmean(r[age_i] for r in g):.1f}")

    r = statistics.correlation(sm, ovr)
    slope = statistics.linear_regression(sm, ovr).slope
    print(f"\nRaw: correlation {r:+.3f}, +1 skill move ~ {slope:+.2f} OVR, "
          f"permutation p = {perm_p(sm, ovr):.4f}")

    # Control for age: correlate skill moves with OVR after removing the age trend.
    z = residual_scores(rows, ovr_i, age_i)
    r_adj = statistics.correlation(sm, z)
    print(f"Age-adjusted: correlation {r_adj:+.3f}, permutation p = {perm_p(sm, z):.4f}")

    print("\nVerdict:", "yes, players with more skill moves tend to have higher ratings"
          if r > 0 and perm_p(sm, ovr) < 0.01 else "no clear evidence of a link",
          f"(skill moves explain about {r * r * 100:.0f}% of OVR variation).")
    print("Note: this is association, not causation; skill moves travel with other strong "
          "attributes such as dribbling and agility.")


if __name__ == "__main__":
    main()
