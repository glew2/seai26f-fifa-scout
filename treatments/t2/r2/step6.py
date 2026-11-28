"""Step 6: a hand-usable rule of thumb for spotting a future star.

"Future star" reuses step1's idea: a young player (Age <= YOUNG_MAX) whose
OVR+ is far above same-age peers (z-surplus >= STAR_Z). We then greedily
build a rule of at most 3 conditions (column <=/>= whole number, no OVR+)
that best matches those players (F1 score), checked on a holdout split.
"""
import json
import operator
import statistics

from step1 import load, age_baseline, YOUNG_MAX
from step2 import TARGET

STAR_Z = 1.0
OPS = {"<=": operator.le, ">=": operator.ge}


def labels(rows, base):
    out = []
    for r in rows:
        a = int(r["Age-"])
        m, s = base[a]
        out.append(a <= YOUNG_MAX and (r[TARGET] - m) / s >= STAR_Z)
    return out


def score(rule, rows, y):
    pred = [all(OPS[op](r[c], t) for c, op, t in rule) for r in rows]
    tp = sum(p and t for p, t in zip(pred, y))
    fp = sum(p and not t for p, t in zip(pred, y))
    fn = sum(t and not p for p, t in zip(pred, y))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


def learn(rows, y):
    feats = [k for k in rows[0] if k != TARGET]
    cands = [(c, op, t) for c in feats
             for t in sorted({round(q) for q in statistics.quantiles([r[c] for r in rows], n=20)})
             for op in OPS]
    rule, best = [], 0.0
    for _ in range(3):
        f, c = max((score(rule + [c], rows, y)[0], c) for c in cands)
        if f <= best:
            break
        rule, best = rule + [c], f
    return rule


def main():
    rows = load()
    y = labels(rows, age_baseline(rows))
    print(f"Future star = age <= {YOUNG_MAX} and OVR z-surplus >= {STAR_Z} "
          f"({sum(y)} of {len(rows)} players)")

    hold = learn(rows[:800], y[:800])
    f, p, r = score(hold, rows[800:], y[800:])
    print(f"Holdout check (learn on 800, test on 200): precision {p:.2f}, recall {r:.2f}, F1 {f:.2f}")

    rule = learn(rows, y)
    f, p, r = score(rule, rows, y)
    print("Rule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"On all players: precision {p:.2f}, recall {r:.2f}, F1 {f:.2f}")
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))


if __name__ == "__main__":
    main()
