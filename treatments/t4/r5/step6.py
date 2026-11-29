"""Step 6: a hand-usable rule of thumb (<= 3 conditions) for spotting a future star (at most 50 oracle labels)."""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from oracle import spent
from step1 import SEED, find_young_stars, fit_predict, load, scores

TOP_FRACTION = 0.10  # "star" = top 10% of the pool by young-star score


def rule_of_thumb(top_fraction=TOP_FRACTION, min_leaf=10):
    # Reuse step 1: label promising players and score the whole pool (true score where labelled).
    _, lab = find_young_stars()
    X, feats = load()
    Xs = StandardScaler().fit_transform(X)
    ids, Y, mu, _ = fit_predict(Xs, lab)
    s = mu.copy()
    s[ids] = scores(Y[:, 0], Y[:, 1], Y[:, 0], Y[:, 1])
    star = s >= np.quantile(s, 1 - top_fraction)

    # A depth-3 tree on raw stats: each root-to-leaf path is a rule of at most 3 conditions.
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=min_leaf, class_weight="balanced",
                                  random_state=SEED).fit(X, star)
    t = tree.tree_
    parent = {}
    for nd in range(t.node_count):
        if t.children_left[nd] != -1:
            parent[t.children_left[nd]] = (nd, "<=")
            parent[t.children_right[nd]] = (nd, ">=")
    leaves = np.where(t.children_left == -1)[0]
    leaf_of = tree.apply(X)
    prec = {lf: star[leaf_of == lf].mean() for lf in leaves}
    best = max(leaves, key=lambda lf: (prec[lf], (leaf_of == lf).sum()))

    rule, nd = [], best
    while nd in parent:
        p, op = parent[nd]
        rule.append([feats[t.feature[p]], op, round(float(t.threshold[p]), 1)])
        nd = p
    rule.reverse()

    hit = np.ones(len(X), bool)
    for f, op, v in rule:
        col = X[:, feats.index(f)]
        hit &= (col <= v) if op == "<=" else (col >= v)
    precision = float(star[hit].mean()) if hit.any() else 0.0
    recall = float((hit & star).sum() / star.sum())
    return rule, int(hit.sum()), precision, recall, float(star.mean())


if __name__ == "__main__":
    rule, n_hit, precision, recall, base = rule_of_thumb()
    print(f"Labelled {spent()} players to learn what a future star looks like.")
    print("Rule of thumb (all must hold):")
    for f, op, v in rule:
        print(f"  {f} {op} {v}")
    print(f"On the 1,000-player pool: rule matches {n_hit} players; "
          f"{precision:.0%} of them are stars (base rate {base:.0%}), catching {recall:.0%} of all stars.")
    print(json.dumps({"rule": rule}))
