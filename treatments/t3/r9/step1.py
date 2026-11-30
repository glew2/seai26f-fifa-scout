"""Step 1: find unusually good young players, labelling at most 50 rows."""
import csv
import json
import math

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_INIT = 15
BATCH = 5
SEED = 1


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r:
            continue
        data.append([float("nan") if v.strip() in ("?", "") else float(v) for v in r])
    return header, np.array(data, dtype=float)


header, D = load(DATA)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_cols = [i for i in range(len(header)) if i not in goal_cols]
X = D[:, feat_cols]
X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
Xs = StandardScaler().fit_transform(X)
n = len(Xs)

labels = {}  # row -> (ovr, age)


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        y = label(i)
    except BudgetSpent:
        return False
    labels[i] = (float(y["OVR+"]), float(y["Age-"]))
    return True


# Desirability: distance to "heaven" (max OVR, min Age), using normalised goals.
def d2h(ovr, age, lo_o, hi_o, lo_a, hi_a):
    no = (ovr - lo_o) / (hi_o - lo_o + 1e-9)
    na = (age - lo_a) / (hi_a - lo_a + 1e-9)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


# 1) Diverse initial sample: points nearest the k-means centroids.
km = KMeans(n_clusters=N_INIT, n_init=10, random_state=SEED).fit(Xs)
for c in km.cluster_centers_:
    order = np.argsort(((Xs - c) ** 2).sum(1))
    for j in order:
        if int(j) not in labels:
            buy(j)
            break

# 2) Active loop: fit surrogates, label optimistic candidates.
rng = np.random.RandomState(SEED)
while len(labels) < BUDGET:
    idx = np.array(sorted(labels))
    Y = np.array([labels[i] for i in idx])
    preds = {}
    for k in range(2):
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=1,
                                   random_state=rng.randint(1 << 30))
        rf.fit(Xs[idx], Y[:, k])
        per_tree = np.stack([t.predict(Xs) for t in rf.estimators_])
        preds[k] = (per_tree.mean(0), per_tree.std(0))
    mo, so = preds[0]
    ma, sa = preds[1]
    lo_o, hi_o = min(mo.min(), Y[:, 0].min()), max(mo.max(), Y[:, 0].max())
    lo_a, hi_a = min(ma.min(), Y[:, 1].min()), max(ma.max(), Y[:, 1].max())
    # optimistic (UCB-style) estimate: a bit higher OVR, a bit younger
    kappa = 1.0 if len(labels) < 35 else 0.3
    score = d2h(mo + kappa * so, ma - kappa * sa, lo_o, hi_o, lo_a, hi_a)
    taken = 0
    for j in np.argsort(score):
        if int(j) in labels:
            continue
        if not buy(j):
            break
        taken += 1
        if taken >= BATCH or len(labels) >= BUDGET:
            break
    if taken == 0:
        break

# 3) Rank the labelled players by true desirability.
idx = np.array(sorted(labels))
Y = np.array([labels[i] for i in idx])
lo_o, hi_o = Y[:, 0].min(), Y[:, 0].max()
lo_a, hi_a = Y[:, 1].min(), Y[:, 1].max()
true_score = d2h(Y[:, 0], Y[:, 1], lo_o, hi_o, lo_a, hi_a)
order = np.argsort(true_score)
picks = [int(idx[o]) for o in order[:10]]

print(f"Labelled {spent()} players (budget {BUDGET}).")
print("Top 10 unusually good young players (lower d2h = better):")
print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'d2h':>6}")
for r, o in enumerate(order[:10], 1):
    print(f"{r:>4} {int(idx[o]):>5} {Y[o, 0]:>6.1f} {Y[o, 1]:>5.1f} {true_score[o]:>6.3f}")
print(json.dumps({"picks": picks}))
