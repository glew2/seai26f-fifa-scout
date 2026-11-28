"""Step 3: Do players with more skill moves really have higher ratings?

Approach: group players by Skill moves (1-5 stars) and compare their average
OVR. Then measure the Pearson correlation between Skill moves and OVR, and
between Skill moves and age-adjusted OVR (step1's residual z-score). This
checks that age is not behind the link. Verdict is "yes" only if both
correlations are positive and clearly non-trivial (r >= MIN_R).
"""
import json
import math

from step1 import load_rows, fit_line, age_adjusted_scores

SKILL = "Skill moves"
OVR = "OVR+"
MIN_R = 0.1  # with n=1000, |r| >= 0.1 is well beyond chance (p < 0.002)


def pearson(xs, ys):
    """Return the Pearson correlation of two equal-length lists."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0


def main():
    rows = load_rows()
    sm = [r[SKILL] for r in rows]
    ovr = [r[OVR] for r in rows]
    adj = [z for _, z in age_adjusted_scores(rows)[0]]

    print(f"Loaded {len(rows)} players.")
    print(f"{'skill':>5} {'players':>7} {'avg OVR':>8} {'avg age-adj z':>14}")
    for level in sorted(set(sm)):
        idx = [i for i, s in enumerate(sm) if s == level]
        print(f"{int(level):>5} {len(idx):>7} "
              f"{sum(ovr[i] for i in idx) / len(idx):>8.2f} "
              f"{sum(adj[i] for i in idx) / len(idx):>14.2f}")

    _, slope = fit_line(sm, ovr)
    r_raw, r_adj = pearson(sm, ovr), pearson(sm, adj)
    print(f"Each extra skill-move star adds {slope:+.2f} OVR points on average.")
    print(f"Correlation Skill moves vs OVR:          r = {r_raw:+.3f}")
    print(f"Correlation Skill moves vs age-adj. OVR: r = {r_adj:+.3f}")

    yes = r_raw >= MIN_R and r_adj >= MIN_R
    print("Answer: " + ("Yes, players with more skill moves tend to have higher ratings."
                        if yes else "No, more skill moves do not clearly mean higher ratings."))
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
