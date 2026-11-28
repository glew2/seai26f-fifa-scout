"""Step 6: a simple rule of thumb for spotting a future star.

Plan:
1. Load the 1,000 players (step1.load_rows) and buy 50 labels spread across
   the quality ranking (step2.label_spread).
2. Fit the OVR and Age ridge models exactly as in step 4 (step2.fit_ridge,
   step4.age_features). Score every pool player as
   z(predicted OVR) - z(predicted Age). The top 10% of the pool are the
   "future stars" the rule should catch. This uses no extra labels.
3. Greedily build a rule of at most 3 conditions "column <=/>= number" on
   free columns. Each step adds the condition that most raises F1 against
   those stars. Stop early if no condition helps.
4. Check the rule against the true labels. On the 50 labelled players, a true
   star is in the top 10% of z(OVR) - z(Age) (step1.rank_young_stars).
"""
import json
import statistics

from oracle import spent
from step1 import load_rows, rank_young_stars
from step2 import label_spread, fit_ridge, features, predict
from step4 import age_features, dot, TOP_SHARE

MAX_CONDS = 3
QUANTS = [k / 20 for k in range(1, 20)]


def holds(rule, r):
    return all(r[c] >= t if op == ">=" else r[c] <= t for c, op, t in rule)


def f1(rule, rows, stars):
    hit = [i for i, r in enumerate(rows) if holds(rule, r)]
    tp = sum(1 for i in hit if i in stars)
    if not tp:
        return 0.0, 0.0, 0.0
    prec, rec = tp / len(hit), tp / len(stars)
    return 2 * prec * rec / (prec + rec), prec, rec


def candidates(rows):
    for c in rows[0]:
        vals = sorted(r[c] for r in rows)
        for t in sorted({round(vals[int(q * (len(vals) - 1))]) for q in QUANTS}):
            yield (c, ">=", t)
            yield (c, "<=", t)


def main():
    rows = load_rows()
    labels = label_spread(rows)
    ids = list(labels)
    w_ovr = fit_ridge([features(rows[i]) for i in ids], [labels[i]["OVR+"] for i in ids])
    w_age = fit_ridge([age_features(rows[i]) for i in ids], [labels[i]["Age-"] for i in ids])

    po = [predict(w_ovr, r) for r in rows]
    pa = [dot(w_age, age_features(r)) for r in rows]
    mo, so = statistics.mean(po), statistics.pstdev(po) or 1.0
    ma, sa = statistics.mean(pa), statistics.pstdev(pa) or 1.0
    score = [(o - mo) / so - (a - ma) / sa for o, a in zip(po, pa)]
    n_star = int(len(rows) * TOP_SHARE)
    stars = set(sorted(range(len(rows)), key=lambda i: -score[i])[:n_star])
    print(f"Players: {len(rows)}, labelled: {spent()}, target stars (pool): {len(stars)}")

    cands = list(candidates(rows))
    rule, best = [], 0.0
    while len(rule) < MAX_CONDS:
        top = max(cands, key=lambda cond: f1(rule + [cond], rows, stars)[0])
        val = f1(rule + [top], rows, stars)[0]
        if val <= best:
            break
        rule.append(top)
        best = val
        print(f"  add {top[0]} {top[1]} {top[2]}: F1 = {val:.3f}")

    fs, prec, rec = f1(rule, rows, stars)
    print(f"Pool check: F1 {fs:.3f}, precision {prec:.2f}, recall {rec:.2f}")

    _, true_score = rank_young_stars(labels, k=len(labels))
    k = max(1, round(len(ids) * TOP_SHARE))
    true_stars = set(sorted(ids, key=lambda i: -true_score[i])[:k])
    caught = [i for i in ids if holds(rule, rows[i])]
    tp = sum(1 for i in caught if i in true_stars)
    print(f"Labelled check: rule flags {len(caught)} of {len(ids)}, "
          f"catches {tp} of {len(true_stars)} true young stars")

    print("Rule: " + " AND ".join(f"{c} {op} {t}" for c, op, t in rule))
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))


if __name__ == "__main__":
    main()
