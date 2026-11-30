"""Step 8: which one stat should each youngster work on to raise his rating most?

Approach:
  * OVR+ costs a label, so we spend the 50-label budget in three parts:
      - the 10 youngsters themselves (10 labels), so the model is anchored
        on their true ratings;
      - their 3 nearest neighbours each in the free stats (up to 30 labels).
        Similar players share a position, and position decides which stats
        count towards OVR, so local data matters most;
      - a diverse k-means sample of the rest of the pool (the remainder),
        so the global model sees every kind of player.
  * Candidate stats are the trainable detailed attributes. We leave out:
      - the six face stats (PAC..PHY), which are summaries of detailed stats;
      - Weak foot and Skill moves, which are 1-5 star scales, not 1-99 stats;
      - the goal columns.
  * Model: Ridge regression of OVR on the candidate stats. We use two
    versions and blend them 50/50:
      - a global fit;
      - a local fit for each youngster, with labelled rows weighted by a
        Gaussian kernel on their distance to him.
  * "Raise his rating the most" is judged at equal effort. We model +5 points
    on a stat, capped at 99, and estimate the OVR gain as
    coef_j * min(5, 99 - x_j). To keep the advice stable, we average the
    gains over 200 bootstrap resamples of the labels. We also report how
    often each stat came out on top.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
N_NEIGH = 3
SEED = 8
STEP = 5.0
N_BOOT = 200
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
NOT_TRAINABLE = FACE + ["Weak foot", "Skill moves"]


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
X_all = D[:, [header.index(h) for h in feat_names]]
col_mean = np.nanmean(X_all, axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
X_all = np.where(np.isnan(X_all), col_mean, X_all)
n = len(X_all)

# Similarity space uses every free stat.
Z_all = np.nan_to_num(StandardScaler().fit_transform(X_all))

# The model uses the trainable detailed stats only.
cand_names = [h for h in feat_names if h not in NOT_TRAINABLE]
cand_cols = [feat_names.index(h) for h in cand_names]
X = X_all[:, cand_cols]
sc = StandardScaler().fit(X)
scale = np.where(sc.scale_ > 0, sc.scale_, 1.0)
Z = (X - sc.mean_) / scale

youngsters = [r for r in YOUNGSTERS if 0 <= r < n]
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


# ---- 1) the youngsters themselves ----
for r in youngsters:
    buy(r)

# ---- 2) their nearest neighbours ----
for r in youngsters:
    d = ((Z_all - Z_all[r]) ** 2).sum(1)
    got = 0
    for j in np.argsort(d):
        if int(j) in labels:
            continue
        if not buy(j):
            break
        got += 1
        if got >= N_NEIGH:
            break

# ---- 3) diverse fill with the remaining budget ----
remaining = BUDGET - len(labels)
if remaining > 0:
    km = KMeans(n_clusters=remaining, n_init=5, random_state=SEED).fit(Z_all)
    for c in km.cluster_centers_:
        for j in np.argsort(((Z_all - c) ** 2).sum(1)):
            if int(j) not in labels:
                buy(j)
                break
        if len(labels) >= BUDGET:
            break

idx = np.array(sorted(labels))
y = np.array([labels[i] for i in idx])
print(f"Labelled {spent()} players (budget {BUDGET}); OVR range {y.min():.0f}-{y.max():.0f}.")

alpha = float(RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z[idx], y).alpha_)
print(f"Ridge alpha {alpha:.3g}; {len(cand_names)} trainable stats considered.")

# Kernel bandwidth: median distance between labelled players in the free-stat space.
Dl = np.sqrt(((Z_all[idx][:, None, :] - Z_all[idx][None, :, :]) ** 2).sum(-1))
h = float(np.median(Dl[Dl > 0])) if np.any(Dl > 0) else 1.0


def gains_for(r, rows, yy):
    """Expected OVR gain for each candidate stat, for youngster r."""
    g = Ridge(alpha=alpha).fit(Z[rows], yy)
    d = np.sqrt(((Z_all[rows] - Z_all[r]) ** 2).sum(1))
    w = np.exp(-0.5 * (d / (0.5 * h)) ** 2) + 1e-3
    loc = Ridge(alpha=alpha).fit(Z[rows], yy, sample_weight=w)
    coef = 0.5 * g.coef_ + 0.5 * loc.coef_
    raw = coef / scale  # OVR per raw stat point
    room = np.clip(99.0 - X[r], 0.0, STEP)
    return raw * room


rng = np.random.RandomState(SEED)
boots = [rng.choice(len(idx), len(idx), replace=True) for _ in range(N_BOOT)]

advice = {}
print("\nBest stat to train (+5 points, capped at 99) per youngster:")
for r in youngsters:
    base = gains_for(r, idx, y)
    G = np.array([gains_for(r, idx[s], y[s]) for s in boots])
    mean_g = 0.5 * base + 0.5 * G.mean(0)
    wins = np.bincount(G.argmax(1), minlength=len(cand_names)) / N_BOOT
    order = np.argsort(-mean_g)
    best = cand_names[order[0]]
    advice[str(r)] = best
    true_ovr = labels.get(r, float("nan"))
    print(f"\n  row {r} (true OVR {true_ovr:.0f}): work on {best}")
    for k in order[:3]:
        print(f"     {cand_names[k]:<20} now {X[r, k]:>5.0f}  gain ~{mean_g[k]:+.2f} OVR  "
              f"(top in {100 * wins[k]:.0f}% of bootstraps)")

print(json.dumps({"advice": advice}))
