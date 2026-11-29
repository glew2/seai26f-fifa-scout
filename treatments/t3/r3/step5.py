"""Step 5: why are the low-rated players low-rated?

Approach:
1. Read the free columns for all 1,000 players.
2. Spend the 50-label budget on a sample that covers the whole rating range.
   Players are split into 10 strata by the mean of their six main ratings.
   Five random players are labelled from each stratum.
3. Fit a ridge + extra-trees blend on the labels, then predict OVR+ for all
   1,000 players. Call the bottom quarter of predictions "low-rated".
4. Measure blame for each free column with two parts:
   - link: Spearman correlation of the column with the true OVR+ of the
     labelled players. Only columns with a positive link can explain a low
     rating.
   - gap: how far the low-rated group sits below everyone else, in pool
     standard deviations. This uses the true labels when enough low-rated
     players are labelled. Otherwise it uses the predicted group.
   blame = gap x link. A column is to blame when low-rated players are much
   weaker in it AND it goes with the rating.
5. As a check, print extra-trees feature importances.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 0
N_STRATA = 10
LOW_PCT = 25.0
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    feats = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[num(r[pos[c]]) if pos[c] < len(r) else np.nan for c in feats]
                  for r in rows[1:]], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(X)
    X[bad] = np.take(med, np.where(bad)[1])
    return feats, X


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    rng = np.random.default_rng(SEED)
    feats, X = load(PATH)
    n = len(X)
    print(f"Loaded {n} players, {len(feats)} free columns.")

    # Stratified sample across the rating range (by mean main rating).
    mcols = [feats.index(c) for c in MAIN if c in feats]
    strength = X[:, mcols].mean(1) if mcols else X.mean(1)
    order = np.argsort(strength)
    strata = np.array_split(order, N_STRATA)
    per = BUDGET // N_STRATA
    chosen = []
    for s in strata:
        chosen += [int(i) for i in rng.permutation(s)[:per]]
    rest = [int(i) for i in rng.permutation(n) if int(i) not in set(chosen)]
    chosen += rest[:BUDGET - len(chosen)]

    labels = {}
    for i in chosen:
        if i in labels:
            continue
        try:
            labels[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            break
    print(f"Labelled {len(labels)} players (oracle spent {spent()}).")

    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])
    Xl = X[idx]

    # Model to extend the labels to the whole pool.
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(Xl, y)
    trees = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2,
                                random_state=SEED, n_jobs=-1).fit(Xl, y)
    pred = 0.5 * (ridge.predict(X) + trees.predict(X))
    pred[idx] = y  # use true values where we have them
    cut = np.percentile(pred, LOW_PCT)
    low = pred <= cut
    print(f"Low-rated = bottom {LOW_PCT:.0f}% of (predicted/true) OVR: "
          f"OVR <= {cut:.1f}, {int(low.sum())} players.")
    print(f"Labelled OVR range {y.min():.0f}-{y.max():.0f}, mean {y.mean():.1f}.")

    sd = X.std(0)
    sd[sd == 0] = 1.0
    y_cut = np.percentile(y, LOW_PCT)
    low_lab = y <= y_cut
    use_true = low_lab.sum() >= 8 and (~low_lab).sum() >= 8

    rows = []
    for c, name in enumerate(feats):
        link = spearman(Xl[:, c], y)
        gap_pool = (X[~low, c].mean() - X[low, c].mean()) / sd[c]
        if use_true:
            gap_true = (Xl[~low_lab, c].mean() - Xl[low_lab, c].mean()) / sd[c]
            gap = 0.5 * (gap_pool + gap_true)
        else:
            gap = gap_pool
        blame = gap * link if link > 0 and gap > 0 else 0.0
        rows.append((name, link, gap, blame, X[low, c].mean(), X[~low, c].mean()))

    rows.sort(key=lambda r: -r[3])
    print("\nColumns most to blame for low ratings:")
    print(f"{'column':>20} {'link(rho)':>9} {'gap(sd)':>8} {'blame':>6} "
          f"{'low mean':>9} {'others':>7}")
    for name, link, gap, blame, ml, mo in rows[:10]:
        print(f"{name:>20} {link:>+9.2f} {gap:>8.2f} {blame:>6.2f} {ml:>9.1f} {mo:>7.1f}")

    imp = trees.feature_importances_
    top_imp = np.argsort(-imp)[:5]
    print("\nCheck - extra-trees importances for OVR+: " +
          ", ".join(f"{feats[i]} {imp[i]:.3f}" for i in top_imp))

    top3 = [r[0] for r in rows[:3]]
    print(f"\nAnswer: low-rated players are low-rated mainly because of weak "
          f"{top3[0]}, {top3[1]} and {top3[2]}.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"stats": top3}))


if __name__ == "__main__":
    main()
