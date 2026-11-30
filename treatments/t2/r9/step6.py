"""Step 6: a hand-usable rule of thumb (<= 3 conditions on free columns) for spotting a future star."""
import json
import statistics

from step1 import load, buy, rank
from step2 import feats, spread, fit
from step4 import age_feats, TOP
from step5 import GOALS

MAX_CONDS = 3


def f1(sel, stars):
    tp = len(sel & stars)
    return 2 * tp / (len(sel) + len(stars)) if sel else 0.0


def learn_rule(rows, stars):
    """Greedy: add the free-column threshold that most improves F1 at recovering the stars."""
    cols = [c for c in rows[0] if c not in GOALS]
    cands = []
    for c in cols:
        vals = sorted(r[c] for r in rows)
        for q in range(5, 100, 5):
            t = int(round(vals[q * len(vals) // 100]))
            cands += [(c, ">=", t), (c, "<=", t)]
    cands = list(dict.fromkeys(cands))
    rule, sel, best = [], set(range(len(rows))), f1(set(range(len(rows))), stars)
    for _ in range(MAX_CONDS):
        top = None
        for c, op, t in cands:
            s = {i for i in sel if (rows[i][c] >= t if op == ">=" else rows[i][c] <= t)}
            sc = f1(s, stars)
            if sc > best + 1e-9:
                best, top, ns = sc, (c, op, t), s
        if top is None:
            break
        rule.append(list(top))
        sel = ns
    return rule, sel, best


def applies(rule, r):
    return all(r[c] >= t if op == ">=" else r[c] <= t for c, op, t in rule)


def main():
    rows = load()
    labels = buy(spread(rows))
    ids = list(labels)
    ovr_model = fit([feats(rows[i]) for i in ids], [labels[i]["OVR+"] for i in ids])
    age_model = fit([age_feats(rows[i]) for i in ids], [labels[i]["Age-"] for i in ids])

    # Pseudo-label the whole pool: "future star" = top 10% by predicted good-and-young score.
    po = [ovr_model(feats(r)) for r in rows]
    pa = [age_model(age_feats(r)) for r in rows]
    mo, so = statistics.mean(po), statistics.pstdev(po) or 1
    ma, sa = statistics.mean(pa), statistics.pstdev(pa) or 1
    sc = [(o - mo) / so - (a - ma) / sa for o, a in zip(po, pa)]
    order = sorted(range(len(rows)), key=lambda i: sc[i], reverse=True)
    stars = set(order[:int(TOP * len(rows))])

    rule, sel, best = learn_rule(rows, stars)
    tp = len(sel & stars)
    print(f"Labelled {len(ids)} players; modelled 'future star' = top {TOP:.0%} of pool "
          f"({len(stars)} players) by predicted OVR-high, Age-low score.")
    print("Rule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"On the pool: rule flags {len(sel)} players, {tp} of them stars "
          f"(precision {tp / max(len(sel), 1):.2f}, recall {tp / len(stars):.2f}, F1 {best:.2f}).")

    # Check against the real (bought) labels.
    true_order, _ = rank(labels)
    true_stars = set(true_order[:max(1, int(TOP * len(ids)))])
    hit = [i for i in ids if applies(rule, rows[i])]
    miss = [i for i in ids if i not in hit]
    print(f"On the {len(ids)} labelled players: rule flags {len(hit)}, "
          f"{len(set(hit) & true_stars)} of the {len(true_stars)} true top players.")
    for name, g in (("flagged", hit), ("others", miss)):
        if g:
            print(f"  {name:>7}: n={len(g):>2} mean OVR {statistics.mean(labels[i]['OVR+'] for i in g):.1f}, "
                  f"mean Age {statistics.mean(labels[i]['Age-'] for i in g):.1f}")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
