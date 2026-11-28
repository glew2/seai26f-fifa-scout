"""Step 6: a hand-checkable rule of thumb for spotting a future star.

Reuses step2's spread labelling and ridge fit, step4's age features and
step5's goal list. The 50 labels are spread over the quality proxy, so the
sample includes both weak and strong players.

A "future star" is a labelled player in the top 20% by OVR - Age, which is
step1's trade-off. Rules are built greedily from up to 3 conditions of the
form "free column >= or <= integer". Each step adds the condition that most
improves F1 on the labelled sample, and a rule must match at least 3 players.
As an extra check, the rule is applied to all 1,000 players and scored with
step4-style models that predict OVR and age.
"""
import json

from oracle import label, spent
from step1 import load
from step2 import features, fit, spread_labels
from step4 import age_features
from step5 import GOALS

STAR_TOP = 0.20
MAX_CONDS = 3
MIN_MATCH = 3


def holds(r, rule):
    return all(r[c] >= t if op == ">=" else r[c] <= t for c, op, t in rule)


def main():
    rows = load()
    ids = list(spread_labels(rows))
    labs = {i: label(i) for i in ids}            # re-asking is free
    score = {i: labs[i]["OVR+"] - labs[i]["Age-"] for i in ids}
    cut = sorted(score.values())[int(len(ids) * (1 - STAR_TOP))]
    star = {i for i in ids if score[i] >= cut}

    def f1(rule):
        sel = [i for i in ids if holds(rows[i], rule)]
        if len(sel) < MIN_MATCH:
            return 0.0
        tp = sum(i in star for i in sel)
        return 2 * tp / (len(sel) + len(star))

    cols = [c for c in rows[0] if c not in GOALS]
    cands = [(c, op, t) for c in cols
             for t in sorted({int(round(rows[i][c])) for i in ids})
             for op in (">=", "<=")]

    rule, best = [], 0.0
    while len(rule) < MAX_CONDS:
        used = {c for c, _, _ in rule}
        trial = max((cand for cand in cands if cand[0] not in used),
                    key=lambda cand: f1(rule + [cand]))
        val = f1(rule + [trial])
        if val <= best:
            break
        rule, best = rule + [trial], val

    sel = [i for i in ids if holds(rows[i], rule)]
    tp = sum(i in star for i in sel)
    print(f"Labelled {spent()} players; star = OVR - Age >= {cut:.1f} "
          f"({len(star)} stars)")
    print("Rule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"On labelled sample: matches {len(sel)}, stars caught {tp}/{len(star)}, "
          f"precision {tp / max(len(sel), 1):.2f}, F1 {best:.2f}")

    w_ovr = fit([features(rows[i]) for i in ids], [labs[i]["OVR+"] for i in ids])
    w_age = fit([age_features(rows[i]) for i in ids], [labs[i]["Age-"] for i in ids])
    pred = lambda w, x: sum(a * b for a, b in zip(w, x))

    def summary(group):
        o = sum(pred(w_ovr, features(r)) for r in group) / len(group)
        a = sum(pred(w_age, age_features(r)) for r in group) / len(group)
        return o, a

    match = [r for r in rows if holds(r, rule)]
    ao, aa = summary(rows)
    print(f"All {len(rows)} players: predicted OVR {ao:.1f}, age {aa:.1f}")
    if match:
        mo, ma = summary(match)
        print(f"{len(match)} rule matches: predicted OVR {mo:.1f}, age {ma:.1f}")
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))


if __name__ == "__main__":
    main()
