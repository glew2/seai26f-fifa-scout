"""Step 6: a hand-applicable rule of thumb (<= 3 free-stat conditions) for spotting a future star."""
import json
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from oracle import spent
from step1 import load, find_good_young
from step4 import build_flagger

MIN_SUPPORT = 10  # a rule must match at least this many of the 1,000 players


def leaf_rules(tree, X):
    """Every root-to-leaf path of a depth<=3 tree as [(col, op, value)], using only <= / >=."""
    t, out = tree.tree_, []

    def walk(node, conds):
        if t.children_left[node] == -1:
            out.append((conds, node))
            return
        j, thr = t.feature[node], t.threshold[node]
        col = X[:, j]
        lo = float(col[col <= thr].max())  # x <= thr  <=>  x <= lo
        hi = float(col[col > thr].min())   # x >  thr  <=>  x >= hi
        walk(t.children_left[node], conds + [(j, "<=", lo)])
        walk(t.children_right[node], conds + [(j, ">=", hi)])

    walk(0, [])
    return out


def matches(X, rule):
    m = np.ones(len(X), bool)
    for j, op, v in rule:
        m &= X[:, j] <= v if op == "<=" else X[:, j] >= v
    return m


def star_rule(X, min_support=MIN_SUPPORT, seed=0):
    # Reuse step 4: <= 50 labels, predicted good-and-young score, top-10% = "future star".
    predict_score, thr = build_flagger(X)
    star = predict_score(X) >= thr
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=min_support, random_state=seed).fit(X, star)
    best = None
    for rule, _ in leaf_rules(tree, X):
        m = matches(X, rule)
        if m.sum() < min_support:
            continue
        prec, rec = star[m].mean(), star[m].sum() / star.sum()
        key = (prec, rec)
        if best is None or key > best[0]:
            best = (key, rule, int(m.sum()))
    (prec, rec), rule, n = best
    return rule, prec, rec, n, star


if __name__ == "__main__":
    X, feats = load()
    rule, prec, rec, n, star = star_rule(X)
    print(f"Labelled {spent()} players. 'Future star' = top 10% predicted good-and-young score "
          f"({int(star.sum())} of {len(X)} players).")
    print("Rule of thumb (all must hold):")
    for j, op, v in rule:
        print(f"  {feats[j]} {op} {v:g}")
    print(f"Matches {n} players; {prec:.0%} of them are predicted stars; catches {rec:.0%} of predicted stars.")

    # Sanity check on real labels (re-asking already-labelled players is free).
    ranked = find_good_young(X)
    idx = np.array([r for r, *_ in ranked])
    s = np.array([sc for *_, sc in ranked])
    hit = matches(X[idx], rule)
    if hit.any():
        print(f"Among {len(idx)} labelled players: {int(hit.sum())} match the rule, mean true score "
              f"{s[hit].mean():.2f} vs {s[~hit].mean() if (~hit).any() else float('nan'):.2f} for the rest.")
    else:
        print(f"None of the {len(idx)} labelled players match the rule.")

    out = [[feats[j], op, round(float(v), 2)] for j, op, v in rule]
    print(json.dumps({"rule": out}))
