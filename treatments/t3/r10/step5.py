"""
step5.py - "Why are the low-rated players low-rated?"

Approach:
  1. Read the free columns for all 1,000 players. OVR+ is hidden and costs
     one label per player.
  2. Spend the 50 labels on a spread-out sample. Run k-means with 50 clusters
     on the standardised free columns, then label the player nearest each
     centre. The sample covers every kind of player, including goalkeepers
     and weak players.
  3. Fit a model for OVR from the free columns: an average of ridge and
     extra-trees. Predict OVR for the whole pool, using the true label where
     we bought one. The "low-rated" group is the bottom 25% of the pool.
  4. Blame for each stat combines two things:
       - how strongly the stat goes with OVR (Spearman rho on the bought
         labels, averaged over bootstrap resamples), and
       - how far the low-rated group falls behind everyone else on that
         stat (gap in pool standard deviations).
     blame = max(rho, 0) * max(-gap, 0). A stat is to blame only if it
     matters for the rating AND the low-rated players are short on it.
  5. Print the ranking, with each stat's correlation and gap. The top 3
     stats are the answer.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
RNG = 42
LOW_FRAC = 0.25
N_BOOT = 300


def find_csv():
    rel = os.path.join("..", "..", "..", "data", "scout1000.csv")
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    free_idx = [i for i, h in enumerate(header)
                if not (h.endswith("+") or h.endswith("-"))]

    def num(r, i):
        v = r[i].strip() if i < len(r) else ""
        try:
            return float(v) if v not in ("", "?") else np.nan
        except ValueError:
            return np.nan

    X = np.array([[num(r, i) for i in free_idx] for r in data], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    rr, cc = np.where(np.isnan(X))
    X[rr, cc] = med[cc]
    return [header[i] for i in free_idx], X


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        k = i
        while k + 1 < len(a) and sa[k + 1] == sa[i]:
            k += 1
        ranks[order[i:k + 1]] = (i + k) / 2.0 + 1
        i = k + 1
    return ranks


def spearman_cols(X, y):
    ry = rankdata(y)
    ry = ry - ry.mean()
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        rx = rankdata(X[:, j])
        rx = rx - rx.mean()
        d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
        out[j] = (rx * ry).sum() / d if d > 0 else 0.0
    return out


def main():
    path = find_csv()
    names, X = load(path)
    n = len(X)
    print(f"Loaded {n} players, {len(names)} free columns from {path}")
    Xs = StandardScaler().fit_transform(X)

    # ---- spread-out labelling ----
    km = KMeans(n_clusters=BUDGET, n_init=4, random_state=RNG).fit(Xs)
    chosen = []
    for c in km.cluster_centers_:
        for j in np.argsort(((Xs - c) ** 2).sum(1)):
            if int(j) not in chosen:
                chosen.append(int(j))
                break
    y = {}
    for j in chosen:
        if len(y) >= BUDGET:
            break
        try:
            y[j] = float(label(j)["OVR+"])
        except BudgetSpent:
            break
    idx = np.array(sorted(y))
    Y = np.array([y[i] for i in idx])
    print(f"Labels spent: {spent()} / {BUDGET}; OVR range {Y.min():.0f}-{Y.max():.0f}")

    # ---- OVR model for the whole pool ----
    ridge = make_pipeline(StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(X[idx], Y)
    trees = ExtraTreesRegressor(n_estimators=300, random_state=RNG,
                                n_jobs=-1).fit(X[idx], Y)
    pred = 0.5 * ridge.predict(X) + 0.5 * trees.predict(X)
    pred[idx] = Y
    cut = np.quantile(pred, LOW_FRAC)
    low = pred <= cut
    print(f"Low-rated group: bottom {LOW_FRAC:.0%} of pool "
          f"(OVR <= {cut:.1f}), {low.sum()} players "
          f"({(Y <= cut).sum()} of them labelled)")

    # ---- how much each stat matters (bootstrapped Spearman on labels) ----
    rng = np.random.default_rng(RNG)
    rho = spearman_cols(X[idx], Y)
    boots = np.zeros((N_BOOT, X.shape[1]))
    m = len(idx)
    for b in range(N_BOOT):
        k = rng.integers(0, m, m)
        boots[b] = spearman_cols(X[idx][k], Y[k])
    rho_b = np.nan_to_num(boots.mean(0))

    # ---- how far low-rated players fall behind ----
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    gap = (X[low].mean(0) - X[~low].mean(0)) / sd

    blame = np.maximum(rho_b, 0) * np.maximum(-gap, 0)
    order = np.argsort(-blame)

    print("\nWhy low-rated players are low-rated (most to blame first):")
    print(f"{'rank':>4}  {'stat':<20} {'rho':>6} {'gap(sd)':>8} {'low avg':>8} "
          f"{'rest avg':>9} {'blame':>7}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4}  {names[j]:<20} {rho_b[j]:>+6.2f} {gap[j]:>+8.2f} "
              f"{X[low, j].mean():>8.1f} {X[~low, j].mean():>9.1f} "
              f"{blame[j]:>7.3f}")

    top = [names[j] for j in order[:3]]
    print(f"\nAnswer: low-rated players are mostly held back by "
          f"{top[0]}, {top[1]} and {top[2]}. These stats rise with OVR, and "
          f"the low-rated group falls furthest behind on them.")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
