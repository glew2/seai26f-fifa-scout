"""Step 6: a hand-usable rule of thumb for spotting a future star.

"Future star" (same idea as steps 1 and 4): a young player (age <= 23) whose
OVR+ surplus over the age trend (step1.age_surplus) is in the top 10%.
We then greedily build a rule of at most 3 conditions "column <= / >= number"
(any column except OVR+; thresholds are whole numbers at percentile cut
points) that best matches those stars by F1 score.
"""
import json

from step1 import load, age_surplus, OVR, AGE
from step4 import MAX_AGE, TOP

MAX_CONDS = 3


def stars(rows):
    """Labels: young and age-surplus in the top TOP share."""
    s = age_surplus(rows)
    thr = sorted(s, reverse=True)[max(0, int(len(s) * TOP) - 1)]
    return [r[AGE] <= MAX_AGE and si >= thr for r, si in zip(rows, s)]


def holds(r, rule):
    return all(r[f] <= t if op == "<=" else r[f] >= t for f, op, t in rule)


def score(rows, label, rule):
    """Return (f1, precision, recall, matches)."""
    hit = [holds(r, rule) for r in rows]
    tp = sum(h and y for h, y in zip(hit, label))
    m, pos = sum(hit), sum(label)
    p = tp / m if m else 0.0
    rc = tp / pos if pos else 0.0
    return (2 * p * rc / (p + rc) if p + rc else 0.0), p, rc, m


def learn(rows, label):
    feats = [k for k in rows[0] if k != OVR]
    rule, best = [], 0.0
    for _ in range(MAX_CONDS):
        cand = None
        for f in feats:
            vals = sorted(r[f] for r in rows)
            cuts = sorted({round(vals[int(len(vals) * q / 20)]) for q in range(1, 20)})
            for t in cuts:
                for op in ("<=", ">="):
                    sc = score(rows, label, rule + [(f, op, t)])[0]
                    if sc > best + 1e-9:
                        best, cand = sc, (f, op, t)
        if cand is None:
            break
        rule.append(cand)
    return rule


if __name__ == "__main__":
    rows = load()
    label = stars(rows)
    print(f"Loaded {len(rows)} players; {sum(label)} 'future stars' "
          f"(age <= {MAX_AGE}, OVR surplus over age trend in top {TOP:.0%}).")
    rule = learn(rows, label)
    print("Rule of thumb (all must hold):")
    for f, op, t in rule:
        print(f"  {f} {op} {t}")
    f1, p, rc, m = score(rows, label, rule)
    print(f"Matches {m} players: precision {p:.0%}, recall {rc:.0%}, F1 {f1:.2f}.")
    picks = [i for i, r in enumerate(rows) if holds(r, rule)]
    print(f"Matched rows (first 15): {picks[:15]}")
    print(json.dumps({"rule": [[f, op, t] for f, op, t in rule]}))
