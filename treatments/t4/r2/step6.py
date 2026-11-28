"""Step 6: a hand-usable rule of thumb (<= 3 conditions) for spotting a future star (<= 50 labels)."""
import json
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from oracle import spent
from step1 import load, d2h, scout_young_stars, SEED
from step4 import fit_goals, TOP


def leaf_rules(tree, names, X):
    """Yield (conditions, leaf id) for each leaf path in a fitted tree."""
    t = tree.tree_

    def cut(j, thr, op):
        col = X[:, j]
        if np.allclose(col, np.round(col)):  # integer stat: snap to a whole number
            return [names[j], op, int(np.floor(thr)) if op == "<=" else int(np.floor(thr)) + 1]
        return [names[j], op, round(float(thr), 2)]

    def walk(node, conds):
        if t.children_left[node] == -1:
            yield conds, node
            return
        j, thr = t.feature[node], t.threshold[node]
        yield from walk(t.children_left[node], conds + [cut(j, thr, "<=")])
        yield from walk(t.children_right[node], conds + [cut(j, thr, ">=")])

    yield from walk(0, [])


def applies(rule, X, names):
    m = np.ones(len(X), bool)
    for c, op, v in rule:
        col = X[:, names.index(c)]
        m &= (col <= v) if op == "<=" else (col >= v)
    return m


if __name__ == "__main__":
    _, names, X = load()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd

    # Labels: reuse step 1's active search (diverse seeds + optimistic picks of young stars).
    ranked = scout_young_stars(X)
    idx = np.array([r for r, *_ in ranked])
    Y = np.array([[o, a] for _, o, a, _ in ranked])
    lo, hi = Y.min(0), Y.max(0)
    print(f"Loaded {len(X)} players; labels bought: {spent()}")

    # Spread labels to the whole pool with step 4's models; "star" = predicted best 10% by d2h.
    score = d2h(*fit_goals(Z, idx, Y)(Z), lo, hi)
    star = score <= np.quantile(score, TOP)
    print(f"Future star = predicted distance-to-heaven in best {TOP:.0%} ({star.sum()} players)")

    # Shallow tree on raw stats -> each leaf path is a rule with <= 3 conditions.
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight="balanced",
                                  random_state=SEED).fit(X, star)
    best, best_f = None, -1
    for conds, _ in leaf_rules(tree, names, X):
        m = applies(conds, X, names)
        if m.sum() == 0:
            continue
        prec, rec = star[m].mean(), star[m].sum() / star.sum()
        f = 2 * prec * rec / (prec + rec + 1e-9)
        if f > best_f:
            best, best_f = conds, f

    m = applies(best, X, names)
    print("Rule of thumb (all must hold):")
    for c, op, v in best:
        print(f"  {c} {op} {v}")
    print(f"On the pool: matches {m.sum()} players, {star[m].mean():.0%} are predicted stars, "
          f"catches {star[m].sum() / star.sum():.0%} of them (base rate {star.mean():.0%})")
    real = d2h(Y[:, 0], Y[:, 1], lo, hi)
    ml = applies(best, X[idx], names)
    if ml.any():
        print(f"Labelled check: matched players' mean real d2h {real[ml].mean():.3f} "
              f"vs {real[~ml].mean() if (~ml).any() else float('nan'):.3f} for the rest (n={ml.sum()})")
    print(json.dumps({"rule": best}))
