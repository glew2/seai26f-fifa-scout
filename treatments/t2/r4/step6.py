"""Step 6: a hand-usable rule of thumb (<= 3 conditions) for spotting a future star (labels <= 50)."""
import csv, json
from oracle import spent
from step1 import DATA, load, ridge, zstats, young_talent_score, find_young_talent
from step2 import cv_error
from step4 import num, TOP_FRAC

MAX_CONDS = 3
MIN_SUPPORT = 10  # a rule must fire on at least this many pool players


def fires(rule, r):
    return all(r[c] is not None and (r[c] >= t if op == ">=" else r[c] <= t)
               for c, op, t in rule)


def f1(rule, raw, star):
    hit = [i for i, r in enumerate(raw) if fires(rule, r)]
    tp = sum(star[i] for i in hit)
    if len(hit) < MIN_SUPPORT or not tp:
        return 0.0, len(hit), tp
    prec, rec = tp / len(hit), tp / sum(star)
    return 2 * prec * rec / (prec + rec), len(hit), tp


if __name__ == "__main__":
    head, feats, X = load()
    picks, labels = find_young_talent(X)
    L = sorted(labels)
    Xl = [X[i] for i in L]

    def fit(goal):
        y = [labels[i][goal] for i in L]
        errs = {lam: cv_error(Xl, y, lam) for lam in (0.3, 1.0, 3.0, 10.0, 30.0)}
        return ridge(Xl, y, min(errs, key=errs.get))

    fo, fa = fit("OVR+"), fit("Age-")
    po = [labels[i]["OVR+"] if i in labels else fo(x) for i, x in enumerate(X)]
    pa = [labels[i]["Age-"] if i in labels else fa(x) for i, x in enumerate(X)]
    oms, ams = zstats(po), zstats(pa)
    score = [young_talent_score(o, a, oms, ams) for o, a in zip(po, pa)]
    thr = sorted(score)[int((1 - TOP_FRAC) * (len(score) - 1))]
    star = [s >= thr for s in score]

    with open(DATA, newline="") as f:
        raw = [{c: num(r[c]) for c in feats} for r in csv.DictReader(f)]

    # candidate conditions: each free column vs. its integer deciles, both directions
    conds = []
    for c in feats:
        vals = sorted(r[c] for r in raw if r[c] is not None)
        for q in range(1, 10):
            t = round(vals[int(q * (len(vals) - 1) / 10)])
            conds += [(c, ">=", t), (c, "<=", t)]
    conds = list(dict.fromkeys(conds))

    rule, best = [], 0.0
    for _ in range(MAX_CONDS):
        cand = max(((f1(rule + [c], raw, star)[0], c) for c in conds
                    if c[0] not in {k[0] for k in rule}), default=(0.0, None))
        if cand[1] is None or cand[0] <= best:
            break
        best, rule = cand[0], rule + [cand[1]]

    sc, n_hit, tp = f1(rule, raw, star)
    lab_hit = [i for i in L if fires(rule, raw[i])]
    lab_star = [i for i in lab_hit if star[i]]
    print(f"Labelled {spent()} players. 'Future star' = top {TOP_FRAC:.0%} young-talent score "
          f"({sum(star)} of {len(raw)} pool players).")
    print("Rule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"Fires on {n_hit} players, {tp} of them stars: precision {tp / max(1, n_hit):.2f}, "
          f"recall {tp / max(1, sum(star)):.2f}, F1 {sc:.2f}")
    print(f"Among labelled players: fires on {len(lab_hit)}, {len(lab_star)} true stars.")
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))
