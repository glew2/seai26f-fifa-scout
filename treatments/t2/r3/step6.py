"""Step 6: a hand-usable rule of thumb for spotting a future star.

Strategy:
  1. Reuse step2's label_spread to label a representative sample (<= 50 players).
  2. Call a labelled player a "star" if he is in the top 20% of step1's balanced
     score (normalised OVR + normalised youth).
  3. Greedily build a rule of at most 3 conditions "free column <=/>= integer",
     each step adding the condition that most improves F1 on the labelled set.
  4. Report the rule's hits on the labelled set and how many of all 1,000
     players it would flag (free columns cost nothing).
"""
import json

from step1 import load, num, rank_young_stars
from step2 import label_spread
from step5 import GOALS

STAR_SHARE = 0.20
MAX_CONDS = 3


def holds(row, cond):
    c, op, t = cond
    v = num(row.get(c))
    if v is None:
        return False
    return v >= t if op == ">=" else v <= t


def f1(rows, idx, stars, rule):
    hit = [i for i in idx if all(holds(rows[i], k) for k in rule)]
    tp = sum(1 for i in hit if i in stars)
    if not tp:
        return 0.0, hit, tp
    p, r = tp / len(hit), tp / len(stars)
    return 2 * p * r / (p + r), hit, tp


def main():
    rows = load()
    labels = label_spread(rows)
    ranked, _ = rank_young_stars(labels)
    idx = list(labels)
    stars = set(ranked[:max(1, round(len(ranked) * STAR_SHARE))])

    cols = [c for c in rows[0] if c not in GOALS]
    rule, best = [], 0.0
    for _ in range(MAX_CONDS):
        cand = None
        for c in cols:
            vals = {round(v) for v in (num(rows[i].get(c)) for i in idx) if v is not None}
            for t in vals:
                for op in (">=", "<="):
                    s = f1(rows, idx, stars, rule + [(c, op, t)])[0]
                    if s > best + 1e-9:
                        best, cand = s, (c, op, t)
        if cand is None:
            break
        rule.append(cand)

    score, hit, tp = f1(rows, idx, stars, rule)
    flagged_all = sum(1 for r in rows if all(holds(r, k) for k in rule))
    print(f"Labelled {len(idx)} players; stars = top {len(stars)} by OVR+youth score")
    print("Rule (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"On labelled set: flags {len(hit)}, true stars {tp}/{len(stars)}, F1 {score:.2f}")
    print(f"Flags {flagged_all} of {len(rows)} players overall")
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))


if __name__ == "__main__":
    main()
