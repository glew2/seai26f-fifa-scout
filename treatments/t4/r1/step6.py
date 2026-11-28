"""Step 6: a simple rule of thumb for spotting a future star.

Idea (reuses step 1): a "future star" is a young player who is unusually good
for his age (OVR beats the age trend by >= 1 std dev, step 1's score).
Fit a depth-3 decision tree on every stat except OVR+ to recognise them, turn
each root-to-leaf path into a hand-checkable rule (at most 3 conditions, all
must hold), and keep the rule with the best F1 score on the data.
"""
import json

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from step1 import load, unusually_good_young


def leaf_rules(tree, feats):
    """Yield each root-to-leaf path as a list of (column, op, threshold)."""
    t = tree.tree_
    def walk(node, path):
        if t.children_left[node] == -1:
            yield path
            return
        c, thr = feats[t.feature[node]], round(float(t.threshold[node]), 2)
        yield from walk(t.children_left[node], path + [(c, "<=", thr)])
        yield from walk(t.children_right[node], path + [(c, ">=", thr)])
    yield from walk(0, [])


def simplify(rule):
    """Merge repeated column/op pairs, keeping the tightest bound."""
    best = {}
    for c, op, v in rule:
        k = (c, op)
        best[k] = v if k not in best else (min if op == "<=" else max)(best[k], v)
    return [[c, op, v] for (c, op), v in best.items()]


def apply_rule(rule, header, X):
    m = np.ones(len(X), bool)
    for c, op, v in rule:
        col = X[:, header.index(c)]
        m &= (col <= v) if op == "<=" else (col >= v)
    return m


def star_rule(header, X, z_cut=1.0):
    _, z, age, _, max_age = unusually_good_young(header, X, k=len(X))
    star = (age <= max_age) & (z >= z_cut)
    feats = [c for c in header if c != "OVR+"]
    Xf = X[:, [header.index(c) for c in feats]]
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5,
                                  class_weight="balanced", random_state=0).fit(Xf, star)
    best = None
    for path in leaf_rules(tree, feats):
        rule = simplify(path)
        hit = apply_rule(rule, header, X)
        tp = (hit & star).sum()
        if tp == 0:
            continue
        prec, rec = tp / hit.sum(), tp / star.sum()
        f1 = 2 * prec * rec / (prec + rec)
        if best is None or f1 > best[0]:
            best = (f1, rule, prec, rec, int(hit.sum()))
    return best, star, max_age


def main():
    header, X = load()
    (f1, rule, prec, rec, n_hit), star, max_age = star_rule(header, X)
    print(f"Players: {len(X)}; 'future star' = age <= {max_age:.0f} and OVR "
          f">= 1 std dev above the typical OVR for that age ({star.sum()} players)\n")
    print("Rule of thumb (all must hold):")
    for c, op, v in rule:
        print(f"  {c} {op} {v:g}")
    print(f"\nPlayers matching the rule: {n_hit}")
    print(f"Precision (matches that are stars): {prec:.2f}")
    print(f"Recall (stars caught by the rule):  {rec:.2f}")
    print(f"F1: {f1:.2f}")
    print(json.dumps({"rule": [[c, op, float(v)] for c, op, v in rule]}))


if __name__ == "__main__":
    main()
