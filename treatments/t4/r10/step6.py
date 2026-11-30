"""Step 6: a hand-usable rule of thumb (<= 3 conditions on free columns) for spotting a future star."""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from oracle import spent
from step1 import Labeller, active_search, bounds_of, forest_predict, heaven_distance, load

STAR_SHARE = 0.10  # "future star" = best 10% of the pool by distance-to-ideal (good AND young)


def leaf_paths(tree, node=0, path=()):
    """Yield (conditions, leaf) for every leaf; a condition is (feature, is_le, threshold)."""
    t = tree.tree_
    if t.children_left[node] == -1:
        yield list(path), node
        return
    f, th = int(t.feature[node]), float(t.threshold[node])
    yield from leaf_paths(tree, t.children_left[node], path + ((f, True, th),))
    yield from leaf_paths(tree, t.children_right[node], path + ((f, False, th),))


def to_rule(conds, X, free):
    """Turn tree splits into exact '<=' / '>=' rules on observed values."""
    rule = []
    for f, le, th in conds:
        col = X[:, f]
        if le:
            rule.append([free[f], "<=", round(float(col[col <= th].max()), 2)])
        else:
            rule.append([free[f], ">=", round(float(col[col > th].min()), 2)])
    return rule


def apply_rule(rule, X, free):
    m = np.ones(len(X), bool)
    for name, op, v in rule:
        c = X[:, free.index(name)]
        m &= (c <= v) if op == "<=" else (c >= v)
    return m


def main():
    _, free, X, _ = load()
    Xs = StandardScaler().fit_transform(X)

    # Spend the budget like step 1: focus labels on the good-and-young region.
    lab = active_search(Xs, lab=Labeller())
    rows = list(lab.cache)
    ovr = np.array([lab.cache[i]["OVR+"] for i in rows])
    age = np.array([lab.cache[i]["Age-"] for i in rows])

    # Estimate both goals for everyone, keeping real labels where we have them.
    mo, _ = forest_predict(Xs, rows, ovr)
    ma, _ = forest_predict(Xs, rows, age)
    mo[rows], ma[rows] = ovr, age
    d = heaven_distance(mo, ma, bounds_of(mo, ma))
    star = d <= np.quantile(d, STAR_SHARE)

    # A depth-3 tree: every root-to-leaf path is a rule with at most 3 conditions.
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, class_weight="balanced",
                                  random_state=0).fit(X, star)
    best, best_f1 = None, -1.0
    for conds, _ in leaf_paths(tree):
        rule = to_rule(conds, X, free)
        m = apply_rule(rule, X, free)
        tp = (m & star).sum()
        f1 = 2 * tp / max(m.sum() + star.sum(), 1)
        if f1 > best_f1:
            best, best_f1 = rule, f1

    m = apply_rule(best, X, free)
    prec = (m & star).sum() / max(m.sum(), 1)
    rec = (m & star).sum() / max(star.sum(), 1)
    lab_m = m[rows]
    lab_star = star[rows]
    print(f"Labelled {spent()} players; {star.sum()} estimated future stars (top {STAR_SHARE:.0%}).")
    print("Rule of thumb (all must hold):")
    for name, op, v in best:
        print(f"  {name} {op} {v}")
    print(f"Pool: rule fires on {m.sum()} players, precision={prec:.2f}, recall={rec:.2f}, "
          f"base rate={star.mean():.2f}")
    print(f"Labelled players: rule fires on {lab_m.sum()}, "
          f"of which {(lab_m & lab_star).sum()} are stars by their real labels; "
          f"mean OVR+ {ovr[lab_m].mean() if lab_m.any() else float('nan'):.1f}, "
          f"mean Age- {age[lab_m].mean() if lab_m.any() else float('nan'):.1f}")
    print(json.dumps({"rule": best}))


if __name__ == "__main__":
    main()
