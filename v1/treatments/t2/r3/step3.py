"""Step 3: do players with more skill moves really have higher ratings?

Approach: compare mean OVR+ per skill-moves level (1-5), fit a linear trend
OVR ~ Skill moves (reusing step1.fit_line), and compute the correlation.
As a robustness check, repeat on age-adjusted OVR (step1.age_surplus) so the
answer is not just an age effect. Verdict "yes" when both trends are positive
and the raw correlation is non-trivial (r > 0.1).
"""
import json

from step1 import load, fit_line, age_surplus, OVR

SM = "Skill moves"


def corr(xs, ys):
    """Pearson correlation coefficient."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


if __name__ == "__main__":
    rows = load()
    sm = [r[SM] for r in rows]
    ovr = [r[OVR] for r in rows]
    adj = age_surplus(rows)

    print(f"Loaded {len(rows)} players.")
    print(f"{'skill':>5} {'players':>7} {'mean OVR':>9} {'mean age-adj':>12}")
    for lvl in sorted(set(sm)):
        idx = [i for i, s in enumerate(sm) if s == lvl]
        print(f"{int(lvl):>5} {len(idx):>7} {sum(ovr[i] for i in idx) / len(idx):>9.1f} "
              f"{sum(adj[i] for i in idx) / len(idx):>+12.1f}")

    _, b = fit_line(sm, ovr)
    _, b_adj = fit_line(sm, adj)
    r, r_adj = corr(sm, ovr), corr(sm, adj)
    print(f"Trend: +{b:.2f} OVR per extra skill-move star (correlation r = {r:.2f})")
    print(f"Age-adjusted: {b_adj:+.2f} OVR per star (r = {r_adj:.2f})")

    yes = b > 0 and b_adj > 0 and r > 0.1
    print("Answer:", "Yes - more skill moves go with higher ratings."
          if yes else "No - skill moves do not clearly go with higher ratings.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))
