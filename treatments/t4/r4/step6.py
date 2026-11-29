"""Step 6: a hand-applicable rule of thumb (<= 3 free-stat conditions) for spotting a future star (good and young)."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from oracle import spent
from step1 import load, get_labels, fit_predict, score, BUDGET, SEED_N, BATCH

STAR_FRAC = 0.10  # "future star" = top 10% of the pool by predicted goodness (high OVR+, low Age-)

if __name__ == "__main__":
    header, X, goals = load()
    feats = [h for h in header if not h.endswith(("+", "-"))]
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)

    # Labelling as in steps 1 and 4: diverse k-means seeds, then UCB rounds aimed at good young players.
    known = {}
    km = KMeans(n_clusters=SEED_N, n_init=10, random_state=0).fit(Xs)
    get_labels({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_}, known)
    while spent() < BUDGET:
        mu, sd, _ = fit_predict(Xs, known)
        ucb = mu + sd
        ucb[list(known)] = -np.inf
        get_labels(np.argsort(-ucb)[:BATCH], known)

    # Star labels for the whole pool. Use the true score for labelled rows and predicted scores elsewhere.
    mu, _, y = fit_predict(Xs, known)
    rows = sorted(known)
    s = mu.copy()
    s[rows] = score(y[:, 0], y[:, 1], y.T)
    thr = np.quantile(s, 1 - STAR_FRAC)
    star = s >= thr

    # Fit a depth-3 tree on raw stats so the thresholds are in readable units.
    # Take the most star-rich leaf (Laplace-smoothed, at least 10 players); its path is the rule.
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(X, star)
    t = tree.tree_
    best, stack = (-1, None), [(0, [])]
    while stack:
        node, path = stack.pop()
        if t.children_left[node] == -1:
            leaf = tree.apply(X) == node
            val = (star[leaf].sum() + 1) / (leaf.sum() + 2)
            if val > best[0]:
                best = (val, path)
            continue
        f, th = t.feature[node], t.threshold[node]
        stack.append((t.children_left[node], path + [(f, "<=", float(np.floor(th)))]))
        stack.append((t.children_right[node], path + [(f, ">=", float(np.ceil(th)))]))

    # Merge repeated features (keep the tightest bound). The result has at most 3 conditions.
    cond = {}
    for f, op, v in best[1]:
        k = (f, op)
        cond[k] = v if k not in cond else (max(cond[k], v) if op == ">=" else min(cond[k], v))
    rule = [[feats[f], op, int(v) if v == int(v) else v] for (f, op), v in cond.items()]

    hit = np.ones(len(X), bool)
    for (f, op), v in cond.items():
        hit &= X[:, f] >= v if op == ">=" else X[:, f] <= v
    lab_hit, lab_star = hit[rows], star[rows]

    print(f"Labels used: {spent()}; star = top {STAR_FRAC:.0%} goodness score (>= {thr:+.2f})")
    print("Rule of thumb (all must hold):")
    for name, op, v in rule:
        print(f"  {name} {op} {v}")
    print(f"Pool: rule flags {hit.sum()} players, {star[hit].mean() if hit.any() else 0:.0%} of them stars "
          f"(base rate {star.mean():.0%}); catches {(hit & star).sum()} of {star.sum()} stars")
    print(f"Labelled players (true labels): rule flags {lab_hit.sum()}, "
          f"{lab_star[lab_hit].mean() if lab_hit.any() else 0:.0%} stars "
          f"vs {lab_star.mean():.0%} among all labelled")
    print(json.dumps({"rule": rule}))
