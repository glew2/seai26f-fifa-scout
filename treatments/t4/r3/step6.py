"""Step 6: a hand-applicable rule of thumb for spotting a future star.

Reuses step1: its active-learning search labels up to 50 players and ranks
them by distance to heaven (high OVR+, young Age-). The top 10 labelled
players are the "future stars". A depth-3 decision tree is fitted on the
labelled players' free columns to separate stars from the rest. The rule is
the path to the leaf with the highest star rate, so it has at most 3
conditions and every one of them must hold. Conditions on the same column
are merged, and each is a free column compared to a number with <= or >=.
"""
import json

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from oracle import spent
from step1 import load, find_young_stars


def star_rule(seed=0, k=10, depth=3):
    """Return (rule, star rows, labelled rows, free-column matrix)."""
    picks, labels, _ = find_young_stars(k=k, seed=seed)
    head, X, goals = load()
    names = [h for h in head if h not in goals]
    idx = sorted(labels)
    y = np.array([i in picks for i in idx], int)

    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=3,
                                  random_state=seed).fit(X[idx], y)
    t = tree.tree_
    best, best_key = None, (-1, -1)

    def walk(node, path):
        nonlocal best, best_key
        if t.children_left[node] == -1:
            n0, n1 = t.value[node][0] * t.n_node_samples[node]
            key = (n1 / (n0 + n1), n1)
            if n1 > 0 and key > best_key:
                best, best_key = path, key
            return
        f, th = names[t.feature[node]], float(t.threshold[node])
        walk(t.children_left[node], path + [(f, "<=", th)])
        walk(t.children_right[node], path + [(f, ">=", th)])

    walk(0, [])
    merged = {}
    for f, op, th in best or []:
        old = merged.get((f, op))
        merged[(f, op)] = th if old is None else (
            min(old, th) if op == "<=" else max(old, th))
    rule = [[f, op, round(th, 2)] for (f, op), th in merged.items()]
    return rule, picks, idx, X, names


def matches(rule, X, names):
    ok = np.ones(len(X), bool)
    for f, op, th in rule:
        col = X[:, names.index(f)]
        ok &= (col <= th) if op == "<=" else (col >= th)
    return ok


if __name__ == "__main__":
    rule, picks, idx, X, names = star_rule()
    ok = matches(rule, X, names)
    hit = [i for i in idx if ok[i]]
    tp = sum(i in picks for i in hit)
    print(f"Labelled {spent()} players; {len(picks)} future stars among them.")
    print("Rule of thumb (all must hold):")
    for f, op, th in rule:
        print(f"  {f} {op} {th}")
    print(f"On labelled players: rule fires on {len(hit)}, of which {tp} are stars "
          f"(precision {tp / max(len(hit), 1):.2f}, recall {tp / len(picks):.2f}).")
    print(f"On the whole pool: rule flags {int(ok.sum())} of {len(X)} players.")
    print(json.dumps({"rule": rule}))
