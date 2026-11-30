"""Step 7: show the best trade-offs between rating (OVR+) and youth (Age-).

Approach:
  * The "best trade-offs" are the Pareto front. A player is on the front if no
    other player is at least as good on both goals and strictly better on one.
    Here that means a higher or equal OVR and a younger or equal age.
  * Goals cost labels, so we spend the 50-label budget in two parts:
      - 20 labels on a diverse k-means sample of the free stats, so the
        surrogate models see the whole space;
      - 30 labels chosen actively by expected hypervolume gain. Two
        RandomForest surrogates (OVR, Age) give a mean and spread for each
        player. We take an optimistic guess: a bit higher OVR and a bit
        younger. We then measure how much that guess would grow the area
        dominated by the current true front. Batches are built greedily,
        and each pick is added to the front as if its guess were true, so
        one batch does not crowd into a single spot.
  * The reported front uses TRUE labels only. Every player on it has
    actually been checked, so the scout is shown no guessed trade-offs.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_INIT = 20
BATCH = 5
SEED = 7
REF = 1.1  # reference point in normalised minimisation space


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r or all(not v.strip() for v in r):
            continue
        vals = []
        for v in r:
            try:
                vals.append(float(v.strip()))
            except ValueError:
                vals.append(float("nan"))
        vals += [float("nan")] * (len(header) - len(vals))
        data.append(vals[:len(header)])
    return header, np.array(data, dtype=float)


header, D = load(DATA)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_names = [h for i, h in enumerate(header) if i not in goal_cols]
X = D[:, [header.index(h) for h in feat_names]]
col_mean = np.nanmean(X, axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
X = np.where(np.isnan(X), col_mean, X)


def engineer(X):
    idx = {h: i for i, h in enumerate(feat_names)}
    face = [h for h in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if h in idx]
    gk = [h for h in feat_names if h.startswith("GK")]
    extra = []
    if face:
        F = np.sort(X[:, [idx[h] for h in face]], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :3].mean(1), F.mean(1)]
    if gk:
        K = X[:, [idx[h] for h in gk]]
        extra += [K.mean(1), K.max(1)]
    A = np.sort(X, axis=1)[:, ::-1]
    extra += [A[:, :5].mean(1), A[:, :10].mean(1)]
    return np.column_stack([X] + extra)


E = engineer(X)
Z = np.nan_to_num(StandardScaler().fit_transform(X))
n = len(X)

labels = {}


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


def pareto_mask(ovr, age):
    ovr, age = np.asarray(ovr), np.asarray(age)
    m = np.ones(len(ovr), dtype=bool)
    for i in range(len(ovr)):
        dom = (ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))
        if dom.any():
            m[i] = False
    return m


def hv2d(P):
    """Hypervolume of 2-D points (both minimised) w.r.t. (REF, REF)."""
    if len(P) == 0:
        return 0.0
    P = P[(P[:, 0] < REF) & (P[:, 1] < REF)]
    if len(P) == 0:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv, best_f2 = 0.0, REF
    for f1, f2 in P:
        if f2 < best_f2:
            hv += (REF - f1) * (best_f2 - f2)
            best_f2 = f2
    return hv


# ---- 1) diverse initial sample ----
km = KMeans(n_clusters=N_INIT, n_init=5, random_state=SEED).fit(Z)
for c in km.cluster_centers_:
    for j in np.argsort(((Z - c) ** 2).sum(1)):
        if int(j) not in labels:
            buy(j)
            break

# ---- 2) active sampling by optimistic hypervolume gain ----
it = 0
while len(labels) < BUDGET:
    idx = np.array(sorted(labels))
    Y = np.array([labels[i] for i in idx])
    mu, sd = [], []
    for k in range(2):
        rf = RandomForestRegressor(n_estimators=150, random_state=SEED + it, n_jobs=-1)
        rf.fit(E[idx], Y[:, k])
        pt = np.stack([t.predict(E) for t in rf.estimators_])
        mu.append(pt.mean(0))
        sd.append(pt.std(0))
    kappa = 1.0 if len(labels) < 40 else 0.4
    oo = mu[0] + kappa * sd[0]
    oa = mu[1] - kappa * sd[1]
    lo_o, hi_o = min(oo.min(), Y[:, 0].min()), max(oo.max(), Y[:, 0].max())
    lo_a, hi_a = min(oa.min(), Y[:, 1].min()), max(oa.max(), Y[:, 1].max())

    def to_min(o, a):
        return np.column_stack([1 - (o - lo_o) / (hi_o - lo_o + 1e-9),
                                (a - lo_a) / (hi_a - lo_a + 1e-9)])

    front = to_min(Y[:, 0], Y[:, 1])
    front = front[pareto_mask(Y[:, 0], Y[:, 1])]
    cand_pts = to_min(oo, oa)
    taken = 0
    while taken < BATCH and len(labels) < BUDGET:
        base = hv2d(front)
        gains = np.full(n, -np.inf)
        for j in range(n):
            if j in labels:
                continue
            gains[j] = hv2d(np.vstack([front, cand_pts[j:j + 1]])) - base
        if not np.isfinite(gains).any():
            break
        if gains.max() <= 1e-12:
            # nothing improves the front: fall back to the best optimistic d2h
            d = np.sqrt((cand_pts ** 2).sum(1))
            d[list(labels)] = np.inf
            j = int(np.argmin(d))
        else:
            j = int(np.argmax(gains))
        if not buy(j):
            break
        front = np.vstack([front, cand_pts[j:j + 1]])  # believer update
        taken += 1
    it += 1
    if taken == 0:
        break

idx = np.array(sorted(labels))
Y = np.array([labels[i] for i in idx])
print(f"Labelled {spent()} players (budget {BUDGET}); "
      f"OVR {Y[:, 0].min():.0f}-{Y[:, 0].max():.0f}, Age {Y[:, 1].min():.0f}-{Y[:, 1].max():.0f}.")

# ---- 3) the Pareto front of the truly labelled players ----
pm = pareto_mask(Y[:, 0], Y[:, 1])
f_idx = idx[pm]
f_Y = Y[pm]
order = np.lexsort((-f_Y[:, 0], f_Y[:, 1]))  # youngest first
f_idx, f_Y = f_idx[order], f_Y[order]

print("\nBest trade-offs between rating and youth (Pareto front, true labels):")
print("No other labelled player is both better-rated and younger than these.")
print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
for r, (o, a) in zip(f_idx, f_Y):
    print(f"{int(r):>5} {o:>6.1f} {a:>5.1f}")
print("Read top to bottom: each step down trades extra years for a higher rating.")

front = [int(r) for r in f_idx]
print(json.dumps({"front": front}))
