"""Step 5: why are the low-rated players low-rated?

Approach:
  * OVR+ costs a label, so we spend the 50-label budget in two parts:
      - 30 labels on a diverse k-means sample of the free stats, so the
        model sees the whole space of players;
      - 20 labels chosen actively among players the current model thinks
        are low-rated. We are explaining that region, so the model must be
        accurate there.
  * We fit a standardized Ridge model of OVR on the free stats. Each
    player's prediction then splits exactly into per-stat parts:
        contribution_j = coef_j * (x_j - pool mean_j)
    A negative part means "this stat pulls the rating below the typical
    player".
  * The low-rated group is the bottom quarter of the pool. We use true
    labels where we have them and model predictions elsewhere. A stat's
    "blame" is the mean amount it drags this group down, counting only
    negative parts.
  * To check stability, we repeat the fit on 300 bootstrap resamples of the
    labels and average the blame. We also report how often each stat lands
    in the top 3.
  * As a model-free cross-check, we show the raw gap (in pool SDs) between
    low-rated and other labelled players, and each stat's correlation with
    OVR.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_INIT = 30
BATCH = 5
SEED = 5
LOW_FRAC = 0.25
N_BOOT = 300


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
scaler = StandardScaler().fit(X)
Z = scaler.transform(X)
Z = np.nan_to_num(Z)
n, p = Z.shape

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
    labels[i] = float(y["OVR+"])
    return True


# ---- 1) diverse initial sample ----
km = KMeans(n_clusters=N_INIT, n_init=5, random_state=SEED).fit(Z)
for c in km.cluster_centers_:
    for j in np.argsort(((Z - c) ** 2).sum(1)):
        if int(j) not in labels:
            buy(j)
            break

# ---- 2) active sampling toward the low-rated region ----
it = 0
while len(labels) < BUDGET:
    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])
    rf = RandomForestRegressor(n_estimators=150, random_state=SEED + it, n_jobs=-1)
    rf.fit(Z[idx], y)
    pt = np.stack([t.predict(Z) for t in rf.estimators_])
    mu, sd = pt.mean(0), pt.std(0)
    score = mu - 0.5 * sd  # low and uncertain first
    taken = 0
    for j in np.argsort(score):
        if int(j) in labels:
            continue
        if not buy(j):
            break
        taken += 1
        if taken >= BATCH or len(labels) >= BUDGET:
            break
    it += 1
    if taken == 0:
        break

idx = np.array(sorted(labels))
y = np.array([labels[i] for i in idx])
print(f"Labelled {spent()} players (budget {BUDGET}); OVR range {y.min():.0f}-{y.max():.0f}.")

# ---- 3) additive model of OVR ----
rcv = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z[idx], y)
alpha = float(rcv.alpha_)
loo = cross_val_predict(Ridge(alpha=alpha), Z[idx], y, cv=LeaveOneOut())
print(f"Ridge alpha {alpha:.3g}; leave-one-out MAE {np.mean(np.abs(loo - y)):.2f} OVR")

pred = rcv.predict(Z)
ovr_all = pred.copy()
ovr_all[idx] = y
cut = np.quantile(ovr_all, LOW_FRAC)
low = np.where(ovr_all <= cut)[0]
print(f"Low-rated group: bottom {LOW_FRAC:.0%} of the pool (OVR <= {cut:.1f}), "
      f"{len(low)} players ({np.sum(np.isin(low, idx))} with true labels).")


def blame_of(model):
    contrib = model.coef_[None, :] * Z[low]  # Z is centred on the pool mean
    return np.maximum(0.0, -contrib).mean(0)


blame = blame_of(rcv)
rng = np.random.RandomState(SEED)
boot = np.zeros((N_BOOT, p))
top3_hits = np.zeros(p)
for b in range(N_BOOT):
    s = rng.choice(len(idx), len(idx), replace=True)
    m = Ridge(alpha=alpha).fit(Z[idx][s], y[s])
    bb = blame_of(m)
    boot[b] = bb
    top3_hits[np.argsort(-bb)[:3]] += 1
blame_avg = 0.5 * blame + 0.5 * boot.mean(0)

# ---- 4) model-free cross-check ----
lab_low = y <= np.quantile(y, 0.33)
gap = Z[idx][lab_low].mean(0) - Z[idx][~lab_low].mean(0)
corr = np.array([np.corrcoef(Z[idx][:, j], y)[0, 1] if Z[idx][:, j].std() > 0 else 0.0
                 for j in range(p)])

order = np.argsort(-blame_avg)
print("\nStats that drag the low-rated players down most (OVR points lost on average):")
print(f"{'rank':>4} {'stat':<20} {'blame':>6} {'top3%':>6} {'gap(SD)':>8} {'corr':>6}")
for r, j in enumerate(order[:10], 1):
    print(f"{r:>4} {feat_names[j]:<20} {blame_avg[j]:>6.2f} "
          f"{100 * top3_hits[j] / N_BOOT:>5.0f}% {gap[j]:>+8.2f} {corr[j]:>+6.2f}")

top3 = [feat_names[j] for j in order[:3]]
print(f"\nAnswer: low-rated players are low-rated mainly because of weak "
      f"{top3[0]}, then {top3[1]} and {top3[2]}.")
print(json.dumps({"stats": top3}))
