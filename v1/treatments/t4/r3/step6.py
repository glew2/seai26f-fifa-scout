"""Step 6: a hand-usable rule of thumb for spotting a future star.

Approach: reuse step1's idea of "unusually good for their age".
1. "Future star" = young (age <= 23) and age-adjusted OVR score >= 1 sd
   (step1's loader and age_adjusted_scores).
2. Greedily build a rule of at most 3 conditions (column <= or >= number),
   all of which must hold. Each step adds the condition that most improves F1
   at matching the future stars. OVR+ is not allowed.
3. Report how well the rule does: precision, recall, and the players it catches.
"""
import json

import numpy as np

from step1 import load_data, age_adjusted_scores, YOUNG_MAX_AGE

STAR_SD = 1.0
MAX_CONDS = 3


def f1(mask, star):
    tp = (mask & star).sum()
    if tp == 0:
        return 0.0, 0.0, 0.0
    p, r = tp / mask.sum(), tp / star.sum()
    return 2 * p * r / (p + r), p, r


def best_rule(header, data, star, max_conds=MAX_CONDS):
    """Greedy search for the AND-rule with the best F1 against `star`."""
    mask, rule, best = np.ones(len(data), bool), [], 0.0
    for _ in range(max_conds):
        cand = None
        for j, col in enumerate(header):
            if col == "OVR+":
                continue
            x = data[:, j]
            for v in np.unique(x):
                for op, cond in (("<=", x <= v), (">=", x >= v)):
                    s = f1(mask & cond, star)[0]
                    if s > best + 1e-9:
                        best, cand = s, (col, op, v, cond)
        if cand is None:
            break
        col, op, v, cond = cand
        mask &= cond
        v = int(v) if float(v).is_integer() else round(float(v), 2)
        rule.append([col, op, v])
    return rule, mask


def main():
    header, data = load_data()
    ovr = data[:, header.index("OVR+")]
    age = data[:, header.index("Age-")]
    score, _ = age_adjusted_scores(ovr, age)
    star = (age <= YOUNG_MAX_AGE) & (score >= STAR_SD)

    print(f"Loaded {len(data)} players. Future star = age <= {YOUNG_MAX_AGE} and "
          f"OVR >= {STAR_SD:.0f} sd above typical for age: {star.sum()} players.\n")

    rule, mask = best_rule(header, data, star)
    s, p, r = f1(mask, star)
    print("Rule of thumb (all must hold):")
    for col, op, v in rule:
        print(f"  {col} {op} {v}")
    print(f"\nPlayers matching the rule: {mask.sum()}")
    print(f"Precision: {p:.0%} of matches are future stars")
    print(f"Recall:    {r:.0%} of future stars are caught")
    print(f"F1:        {s:.2f}\n")

    hits = np.where(mask)[0]
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4} {'Score(sd)':>10}  Star?")
    for i in hits[:15]:
        print(f"{i:>5} {int(age[i]):>4} {int(ovr[i]):>4} {score[i]:>10.2f}  "
              f"{'yes' if star[i] else 'no'}")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
