"""Step 6: A simple rule of thumb for spotting a future star.

Approach: a "future star" is what step1/step4 already call one: a young
player (age <= YOUNG_MAX_AGE) whose OVR is at least Z_MIN standard deviations
above what is expected for his age. We then greedily build a rule of at most
3 conditions (column <= or >= a whole number, all must hold, OVR+ not allowed).
Each step adds the condition that best matches the real stars, measured by
F1 (balance of catching stars vs. avoiding false alarms). Thresholds are
rounded percentiles of each column, so the scout gets round numbers.
"""
import json

from step1 import load_rows, age_adjusted_scores, YOUNG_MAX_AGE
from step4 import Z_MIN

MAX_CONDITIONS = 3
OPS = {"<=": lambda v, t: v <= t, ">=": lambda v, t: v >= t}


def f1(mask, star):
    tp = sum(m and s for m, s in zip(mask, star))
    total = sum(mask) + sum(star)
    return 2 * tp / total if total else 0.0


def thresholds(values):
    vals = sorted(values)
    return sorted({round(vals[int(len(vals) * q / 100)]) for q in range(5, 100, 5)})


def main():
    rows = load_rows()
    scores, _ = age_adjusted_scores(rows)
    star = [r["Age-"] <= YOUNG_MAX_AGE and z >= Z_MIN for r, (_, z) in zip(rows, scores)]
    feats = [k for k in rows[0] if k != "OVR+"]
    cands = {f: thresholds([r[f] for r in rows]) for f in feats}

    rule, mask, best = [], [True] * len(rows), 0.0
    for _ in range(MAX_CONDITIONS):
        step = None
        for f in feats:
            for op, fn in OPS.items():
                for t in cands[f]:
                    m = [a and fn(r[f], t) for a, r in zip(mask, rows)]
                    s = f1(m, star)
                    if s > best + 1e-9:
                        best, step = s, ([f, op, t], m)
        if step is None:
            break
        rule.append(step[0])
        mask = step[1]

    tp = sum(m and s for m, s in zip(mask, star))
    print(f"Loaded {len(rows)} players; {sum(star)} are future stars "
          f"(age <= {YOUNG_MAX_AGE}, age-adjusted OVR z >= {Z_MIN}).")
    print("Rule of thumb (all must hold):")
    for f, op, t in rule:
        print(f"  {f} {op} {t}")
    print(f"Rule picks {sum(mask)} players, {tp} of them real stars: "
          f"precision {tp / max(sum(mask), 1):.0%}, recall {tp / max(sum(star), 1):.0%}, "
          f"F1 {best:.2f}.")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
