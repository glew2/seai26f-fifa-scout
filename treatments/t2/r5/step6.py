"""Step 6: a hand-usable rule of thumb (<= 3 free-stat conditions) for spotting a future star."""
import json
from oracle import label, spent
from step1 import load, zs
from step2 import train_ovr_model
from step4 import train_models, TOP_SHARE

OPS = {">=": lambda v, t: v >= t, "<=": lambda v, t: v <= t}


def f1(hit, stars):
    tp = len(hit & stars)
    return 2 * tp / (len(hit) + len(stars)) if hit else 0.0


def learn_rule(rows, stars, max_conds=3):
    """Greedy: add the condition that most improves F1 at matching the star set."""
    cands = []
    for c in rows[0]:
        vals = sorted(r[c] for r in rows)
        for t in sorted({round(vals[int(q / 20 * (len(vals) - 1))]) for q in range(1, 20)}):
            for op in OPS:
                cands.append((c, op, t, {i for i, r in enumerate(rows) if OPS[op](r[c], t)}))
    rule, hit, best = [], set(range(len(rows))), f1(set(range(len(rows))), stars)
    for _ in range(max_conds):
        c, op, t, s = max(cands, key=lambda k: f1(hit & k[3], stars))
        if f1(hit & s, stars) <= best:
            break
        rule.append([c, op, t])
        hit &= s
        best = f1(hit, stars)
    return rule, hit, best


if __name__ == "__main__":
    rows = load()
    ovr, age = train_models(rows)  # step 2's 50 labels, spread over the free-stat range

    # "Future star" = top share of the pool on step 4's trade-off score (high OVR, young).
    sc = [o - 0.7 * a for o, a in zip(zs([ovr(r) for r in rows]), zs([age(r) for r in rows]))]
    bar = sorted(sc, reverse=True)[int(TOP_SHARE * len(rows)) - 1]
    stars = {i for i, s in enumerate(sc) if s >= bar}

    rule, hit, score = learn_rule(rows, stars)
    tp = len(hit & stars)
    print(f"Labelled {spent()} players. Stars (pool top {TOP_SHARE:.0%} by predicted score): {len(stars)}")
    print("Rule of thumb - a player looks like a future star if ALL hold:")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"Pool: rule flags {len(hit)} players, {tp} of them stars "
          f"(precision {tp / max(1, len(hit)):.0%}, recall {tp / len(stars):.0%}, F1 {score:.2f})")

    # Check against the true labels we already bought (re-asking is free).
    _, picks, _ = train_ovr_model(rows)
    lab = {i: label(i) for i in picks}
    for name, grp in (("match rule", [i for i in picks if i in hit]),
                      ("do not match", [i for i in picks if i not in hit])):
        if grp:
            mo = sum(lab[i]["OVR+"] for i in grp) / len(grp)
            ma = sum(lab[i]["Age-"] for i in grp) / len(grp)
            print(f"Labelled players that {name}: {len(grp):>3}, mean OVR {mo:.1f}, mean Age {ma:.1f}")
    print(json.dumps({"rule": rule}))
