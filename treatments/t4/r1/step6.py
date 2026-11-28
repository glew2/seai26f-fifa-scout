"""Step 6: a hand-usable rule of thumb (<= 3 conditions, all must hold) for spotting a future star.

A future star = high OVR+ and low Age- (step 1's utility), in the top 10% of the pool.
With at most 50 oracle labels on a representative sample, step 2's models predict
OVR+ and Age- for the whole pool. A depth-3 decision tree on the free columns then
imitates the "star" flag, and the leaf whose path works best (F1) becomes the rule.
"""
import json

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from oracle import spent
from step1 import BUDGET, load, utility
from step2 import diverse_labels, fit_predict

TOP_SHARE = 0.10


def paths(t, node=0, conds=()):
    if t.children_left[node] == -1:
        yield list(conds)
        return
    f, th = int(t.feature[node]), float(t.threshold[node])
    yield from paths(t, t.children_left[node], conds + ((f, "<=", th),))
    yield from paths(t, t.children_right[node], conds + ((f, ">=", th),))


def snap(X, f, op, th):
    """Turn a tree split into a simple number from the data, keeping the same split."""
    col = X[:, f]
    v = col[col <= th].max() if op == "<=" else col[col > th].min()
    return int(v) if float(v).is_integer() else round(float(v), 2)


def apply_rule(X, rule):
    m = np.ones(len(X), bool)
    for f, op, v in rule:
        m &= X[:, f] <= v if op == "<=" else X[:, f] >= v
    return m


def f1(m, star):
    tp = (m & star).sum()
    return 0.0 if tp == 0 else 2 * tp / (m.sum() + star.sum())


def main():
    _, names, X = load()
    labels = diverse_labels(X, X[:0])
    idx = np.array(sorted(labels))
    y_ovr = np.array([labels[i]["OVR+"] for i in idx])
    y_age = np.array([labels[i]["Age-"] for i in idx])

    p_o, p_a = fit_predict(X[idx], y_ovr, X), fit_predict(X[idx], y_age, X)
    u = utility(p_o, p_a, p_o, p_a)
    star = u >= np.quantile(u, 1 - TOP_SHARE)

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(X, star)
    best, best_f1 = None, -1.0
    for conds in paths(tree.tree_):
        rule = [(f, op, snap(X, f, op, th)) for f, op, th in conds]
        s = f1(apply_rule(X, rule), star)
        if s > best_f1:
            best, best_f1 = rule, s

    m = apply_rule(X, best)
    prec = (m & star).sum() / max(m.sum(), 1)
    rec = (m & star).sum() / star.sum()
    ml = m[idx]
    print(f"Labelled {spent()} players (budget {BUDGET}). Star = top {TOP_SHARE:.0%} predicted score.")
    print("Rule: " + " AND ".join(f"{names[f]} {op} {v}" for f, op, v in best))
    print(f"Pool: rule matches {m.sum()} players; precision {prec:.2f}, recall {rec:.2f}, F1 {best_f1:.2f}")
    if ml.any():
        print(f"Labelled players matching rule: {ml.sum()}, mean OVR {y_ovr[ml].mean():.1f}, "
              f"mean Age {y_age[ml].mean():.1f}")
    if (~ml).any():
        print(f"Labelled players not matching: {(~ml).sum()}, mean OVR {y_ovr[~ml].mean():.1f}, "
              f"mean Age {y_age[~ml].mean():.1f}")
    print(json.dumps({"rule": [[names[f], op, v] for f, op, v in best]}))


if __name__ == "__main__":
    main()
