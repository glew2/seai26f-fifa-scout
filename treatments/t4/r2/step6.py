"""Step 6: a simple rule of thumb for spotting a future star.

Approach: call a player a "future star" if he is young and his age-adjusted
surprise z (step 1) is in the top 10% of young players, the same bar as in
step 4. Then greedily build a rule of at most 3 conditions, each of the form
"column <= number" or "column >= number". The rule may use any column except
OVR+. At each step we add the condition that most improves F1 against the
star label, and we stop when no condition helps. Thresholds are whole
numbers taken from data quantiles, so a scout can check them by hand.
"""
import json

import numpy as np

from step1 import load, unusually_good_young, YOUNG_MAX_AGE
from step4 import TOP_FRACTION

MAX_CONDITIONS = 3


def f1(pred, y):
    tp = np.sum(pred & y)
    return 2 * tp / (pred.sum() + y.sum()) if tp else 0.0


def find_rule(header, X, y, max_conditions=MAX_CONDITIONS):
    cols = [c for c in header if c != "OVR+"]
    rule, mask, best = [], np.ones(len(X), bool), f1(np.ones(len(X), bool), y)
    for _ in range(max_conditions):
        cand = None
        for c in cols:
            v = X[:, header.index(c)]
            for t in np.unique(np.round(np.quantile(v, np.linspace(0.05, 0.95, 19))))):
                for op, m in (("<=", v <= t), (">=", v >= t)):
                    s = f1(mask & m, y)
                    if s > best + 1e-9:
                        best, cand = s, (c, op, int(t), m)
        if cand is None:
            break
        rule.append(list(cand[:3]))
        mask &= cand[3]
    return rule, mask, best


def main():
    header, X = load()
    _, _, age, _, z = unusually_good_young(header, X)
    young = age <= YOUNG_MAX_AGE
    bar = np.quantile(z[young], 1 - TOP_FRACTION)
    star = young & (z >= bar)
    print(f"Future star = age <= {YOUNG_MAX_AGE} and age-adjusted z >= {bar:.2f} "
          f"({star.sum()} of {len(X)} players)")

    rule, hit, score = find_rule(header, X, star)
    print("\nRule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    tp = int(np.sum(hit & star))
    print(f"\nRule flags {hit.sum()} players; {tp} are future stars "
          f"(precision {tp / max(hit.sum(), 1):.0%}, recall {tp / star.sum():.0%}, F1 {score:.2f}).")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
