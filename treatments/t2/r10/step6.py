"""Step 6: a simple hand-applicable rule of thumb for spotting a future star."""
import json

from oracle import label, spent
from step1 import load, features, ridge_fit, BUDGET
from step2 import loo_error
from step4 import mean_sd, scaler, TOP, LAMS

MAX_CONDS = 3


def holds(r, rule):
    return all(r[c] is not None and (r[c] >= t if op == ">=" else r[c] <= t)
               for c, op, t in rule)


def f1(match, star):
    tp = sum(1 for m, s in zip(match, star) if m and s)
    if not tp:
        return 0.0
    prec, rec = tp / sum(match), tp / sum(star)
    return 2 * prec * rec / (prec + rec)


def star_rule():
    head, pool = load()
    raw = [features(r) for r in pool]
    z = scaler(raw)
    Fp = [z(f) for f in raw]

    # Label a spread of players along overall skill (as in steps 2, 4 and 5)
    order = sorted(range(len(pool)), key=lambda i: Fp[i][0] + Fp[i][1])
    step = len(order) / BUDGET
    ids = sorted({order[int(step * (j + 0.5))] for j in range(BUDGET)})
    labs = {i: label(i) for i in ids}
    X = [Fp[i] for i in ids]

    # Learn OVR and Age, then score every pool player as in step 4
    models = {}
    for g in ("OVR+", "Age-"):
        y = [labs[i][g] for i in ids]
        lam = min(LAMS, key=lambda l: loo_error(X, y, l))
        models[g] = ridge_fit(X, y, lam)
    po = [models["OVR+"](f) for f in Fp]
    pa = [models["Age-"](f) for f in Fp]
    mo, so = mean_sd(po)
    ma, sa = mean_sd(pa)
    score = [(o - mo) / so - (a - ma) / sa for o, a in zip(po, pa)]
    cut = sorted(score)[int(len(score) * (1 - TOP))]
    star = [s >= cut for s in score]  # "future star" = predicted top 10% young talent

    # Greedy search for <= 3 threshold conditions on free columns, maximizing F1
    cols = [h for h in head if h[-1] not in "+-"]
    cands = []
    for c in cols:
        vals = sorted(r[c] for r in pool if r[c] is not None)
        thr = sorted({round(vals[int(len(vals) * q / 20)]) for q in range(1, 20)})
        cands += [(c, op, t) for t in thr for op in (">=", "<=")]

    rule, best = [], 0.0
    for _ in range(MAX_CONDS):
        top = max(cands, key=lambda cd: f1([holds(r, rule + [cd]) for r in pool], star))
        val = f1([holds(r, rule + [top]) for r in pool], star)
        if val <= best + 1e-9:
            break
        rule, best = rule + [top], val

    match = [holds(r, rule) for r in pool]
    tp = sum(1 for m, s in zip(match, star) if m and s)
    lab_in = [labs[i] for i in ids if match[i]]
    lab_out = [labs[i] for i in ids if not match[i]]
    return rule, best, sum(match), sum(star), tp, lab_in, lab_out


def avg(rows, g):
    return sum(r[g] for r in rows) / len(rows) if rows else float("nan")


if __name__ == "__main__":
    rule, best, n_match, n_star, tp, lab_in, lab_out = star_rule()
    print(f"Labelled {spent()} players (spread over skill level).")
    print(f"Future star = predicted top {TOP:.0%} of the pool on OVR up / age down.")
    print("Rule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"Pool: rule picks {n_match} players, {tp} of {n_star} predicted stars "
          f"(precision {tp / max(n_match, 1):.2f}, recall {tp / max(n_star, 1):.2f}, F1 {best:.2f})")
    print(f"Labelled players matching rule: n={len(lab_in)}, mean OVR {avg(lab_in, 'OVR+'):.1f}, "
          f"mean age {avg(lab_in, 'Age-'):.1f}")
    print(f"Labelled players not matching: n={len(lab_out)}, mean OVR {avg(lab_out, 'OVR+'):.1f}, "
          f"mean age {avg(lab_out, 'Age-'):.1f}")
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))
