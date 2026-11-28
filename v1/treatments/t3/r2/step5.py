"""Step 5: Why are the low-rated players low-rated?

Approach
--------
1. "Low-rated" means OVR+ in the bottom quarter of fifa1000.csv. Everyone
   else is the "typical" reference group.
2. Learn how OVR+ depends on every other column with a gradient boosting
   model, as in step 2. It is checked with 5-fold cross-validation, so we
   know it tracks the rating well before trusting it.
3. Counterfactual blame. For each low-rated player and each stat, set only
   that stat to the median of the typical group. The model then predicts a
   new OVR. The rise in predicted OVR is how much that stat holds him back.
   The blame for a stat is the average rise over all low-rated players.
   - A stat that is low but does not affect OVR gets little blame.
   - A stat that matters but is not low also gets little blame.
4. To make the ranking stable, the blame is averaged over models trained on
   5 bootstrap resamples. A plain view is also printed for comparison: the
   gap between groups in standard-deviation units, and the Spearman
   correlation with OVR.
5. The 3 stats with the largest blame are the answer, worst first.
"""

import csv
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
LOW_PCT = 25.0
N_MODELS = 5
SEED = 0
TOP_SHOW = 12


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def make_model(seed):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=15, l2_regularization=1.0,
                                         random_state=seed)


def rankdata(a):
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    r = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3:
        return 0.0
    rx, ry = rankdata(x[m]), rankdata(y[m])
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def main():
    header, data = load_csv(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    feats = [h for h in header if h != TARGET]
    y_all = data[:, col[TARGET]]
    keep = ~np.isnan(y_all)
    X = data[keep][:, [col[h] for h in feats]]
    y = y_all[keep]
    n = len(y)

    low_cut = float(np.percentile(y, LOW_PCT))
    low = y <= low_cut
    typ = ~low
    print(f"Loaded {n} players. Low-rated: OVR+ <= {low_cut:g} "
          f"({int(low.sum())} players, mean OVR {y[low].mean():.1f}); "
          f"typical group: {int(typ.sum())} players, mean OVR {y[typ].mean():.1f}.")

    # Check that the model tracks OVR before trusting its explanations.
    oof = np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        m = make_model(SEED).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    mae = float(np.mean(np.abs(oof - y)))
    print(f"Model check: 5-fold CV MAE = {mae:.2f} OVR points.")

    typical_val = np.nanmedian(X[typ], axis=0)
    Xlow = X[low]

    # Counterfactual blame, averaged over bootstrap-trained models.
    rng = np.random.default_rng(SEED)
    blame = np.zeros((N_MODELS, len(feats)))
    for b in range(N_MODELS):
        idx = rng.integers(0, n, n)
        m = make_model(SEED + b).fit(X[idx], y[idx])
        base = m.predict(Xlow)
        for j in range(len(feats)):
            Xc = Xlow.copy()
            Xc[:, j] = typical_val[j]
            blame[b, j] = float(np.mean(m.predict(Xc) - base))
    mean_blame = blame.mean(axis=0)
    sd_blame = blame.std(axis=0)

    # Plain descriptive view.
    sd_all = np.nanstd(X, axis=0)
    sd_all[sd_all < 1e-9] = 1.0
    gap = (np.nanmean(X[low], axis=0) - np.nanmean(X[typ], axis=0)) / sd_all
    rho = np.array([spearman(X[:, j], y) for j in range(len(feats))])

    order = sorted(range(len(feats)), key=lambda j: (-mean_blame[j], j))
    print("\nStats holding the low-rated players back (largest blame first).")
    print("blame = average OVR gain if only that stat were raised to typical.")
    print(f"{'rank':>4} {'stat':>22} {'blame':>7} {'+-':>5} {'low avg':>8} "
          f"{'typical':>8} {'gap(sd)':>8} {'rho':>6}")
    for r, j in enumerate(order[:TOP_SHOW], 1):
        print(f"{r:>4} {feats[j]:>22} {mean_blame[j]:>+7.2f} {sd_blame[j]:>5.2f} "
              f"{np.nanmean(Xlow[:, j]):>8.1f} {typical_val[j]:>8.1f} "
              f"{gap[j]:>+8.2f} {rho[j]:>+6.2f}")

    by_gap = sorted(range(len(feats)), key=lambda j: gap[j])[:5]
    print("\nFor comparison, the 5 stats with the biggest raw gap (low vs typical):")
    print("  " + ", ".join(f"{feats[j]} ({gap[j]:+.2f} sd)" for j in by_gap))

    top3 = [feats[j] for j in order[:3]]
    total = float(np.sum(np.clip(mean_blame, 0, None)))
    share = sum(mean_blame[j] for j in order[:3]) / total if total > 0 else 0.0
    print("\nAnswer:")
    print(f"  Low-rated players are low mainly because of weak {top3[0]}, "
          f"{top3[1]} and {top3[2]}. Raising each alone to the typical level would "
          f"add about {mean_blame[order[0]]:.1f}, {mean_blame[order[1]]:.1f} and "
          f"{mean_blame[order[2]]:.1f} OVR points; together they carry "
          f"{100 * share:.0f}% of the total single-stat blame.")

    print(json.dumps({"stats": top3}))


if __name__ == "__main__":
    main()
