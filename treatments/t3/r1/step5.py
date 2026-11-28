"""step5.py - Why are the low-rated players low-rated?

Question: which free stats hold the low-rated players back the most?

Strategy (label budget: 50 players):
  1. Read the free columns of the 1,000-player pool and standardise them.
  2. Label 50 players in two parts:
       - 35 for coverage: the player nearest each of 35 KMeans centres.
       - 15 targeted at the low end: fit a quick model, then label the players
         predicted lowest (spread out with KMeans), so the model is sharp where
         the question lives.
  3. Fit an OVR+ model on the raw free columns: the mean of ridge regression
     and extra trees.
  4. Define the low-rated group as the bottom 25% of the pool. Labelled
     players use their true OVR; the rest use the model's prediction.
  5. Blame each stat with a "what if" test. For each column, lift the
     low-rated players' value up to the typical value (median) of the other
     players, keep every other stat the same, and measure how much the
     predicted OVR rises. The bigger the rise, the more that stat is to blame.
     Report the stat gaps as well, for context.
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

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SEED = 35
SEED = 0
LOW_Q = 25.0  # bottom 25% counts as "low-rated"


def num(v):
    v = v.strip()
    if v in ("", "?"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array([[num(r[j]) if j < len(r) else np.nan for j in free_idx]
                  for r in data], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return [header[j] for j in free_idx], X


def make_models():
    return [make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40))),
            ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)]


def main():
    cols, X = load(PATH)
    n = len(X)
    Z = StandardScaler().fit_transform(X)
    print(f"Loaded {n} players, {len(cols)} free columns.")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            labels[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            return False
        return True

    # ---- 1. coverage labels ---------------------------------------------
    km = KMeans(n_clusters=N_SEED, n_init=10, random_state=SEED).fit(Z)
    for c in km.cluster_centers_:
        for i in np.argsort(np.linalg.norm(Z - c, axis=1)):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Coverage labels: {len(labels)}")

    # ---- 2. targeted labels at the low end -------------------------------
    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    quick = [m.fit(X[L], y) for m in make_models()]
    p = np.mean([m.predict(X) for m in quick], axis=0)
    left = BUDGET - spent()
    if left > 0:
        cand = np.array([i for i in np.argsort(p) if int(i) not in labels][:150])
        k = min(left, len(cand))
        km2 = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z[cand])
        for c in km2.cluster_centers_:
            for j in np.argsort(np.linalg.norm(Z[cand] - c, axis=1)):
                if int(cand[j]) not in labels:
                    buy(cand[j])
                    break
    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    print(f"Labelled {len(L)} players (spent={spent()}); "
          f"OVR {y.min():.0f}-{y.max():.0f}, mean {y.mean():.1f}")

    # ---- 3. final model ---------------------------------------------------
    models = [m.fit(X[L], y) for m in make_models()]

    def predict(A):
        return np.mean([m.predict(A) for m in models], axis=0)

    ovr = predict(X)
    ovr[L] = y  # true labels where we have them
    bar = float(np.percentile(ovr, LOW_Q))
    low = ovr <= bar
    rest = ~low
    print(f"Low-rated group: OVR <= {bar:.1f} -> {int(low.sum())} players "
          f"(mean OVR {ovr[low].mean():.1f} vs {ovr[rest].mean():.1f} for the rest)")

    # ---- 4. what-if blame ------------------------------------------------
    XL_low = X[low]
    base = predict(XL_low)
    typical = np.median(X[rest], axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    gains, gaps = [], []
    for j in range(len(cols)):
        Xc = XL_low.copy()
        Xc[:, j] = np.maximum(Xc[:, j], typical[j])  # only lift, never lower
        gains.append(float(np.mean(predict(Xc) - base)))
        gaps.append(float((typical[j] - np.median(XL_low[:, j])) / sd[j]))
    gains = np.array(gains)
    gaps = np.array(gaps)
    order = np.argsort(-gains)

    print("\nStats most to blame (lift low-rated players to the typical value):")
    print(f"{'rank':>4} {'stat':>20} {'low med':>8} {'typical':>8} "
          f"{'gap (sd)':>9} {'OVR gain':>9}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4} {cols[j]:>20} {np.median(XL_low[:, j]):>8.1f} "
              f"{typical[j]:>8.1f} {gaps[j]:>+9.2f} {gains[j]:>+9.2f}")

    top3 = [cols[j] for j in order[:3]]
    print(f"\nAnswer: the low-rated players are held back most by "
          f"{', '.join(top3)}. Lifting each one alone to the typical level of "
          f"the other players raises their predicted OVR by "
          f"{', '.join(f'{gains[j]:+.1f}' for j in order[:3])} points.")
    print("Note: this is what the model learned from 50 labels; stats that move "
          "together share the blame.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"stats": top3}))


if __name__ == "__main__":
    main()
