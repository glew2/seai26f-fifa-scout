"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Approach:
  * Spend the 50-label budget on a *diverse, representative* sample of the
    labelled pool. We run k-means on the free stats of the guess players and
    the pool together, then label the pool player nearest each centroid.
    The training set then covers the region where we must predict.
  * Add a few rating-style engineered features. OVR is roughly "best
    position-weighted average", so max and top-k summaries help.
  * Compare Ridge, RandomForest, GradientBoosting and blends of them with
    leave-one-out CV on the labelled rows. Refit the best on all 50 labels
    and predict the 200 guess players.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
GUESS = "../../../data/guess_reports.csv"
BUDGET = 50
SEED = 1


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
            v = v.strip()
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(float("nan"))
        data.append(vals)
    return header, np.array(data, dtype=float)


header, D = load(DATA)
gheader, G = load(GUESS)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_names = [h for i, h in enumerate(header) if i not in goal_cols]
feat_cols = [header.index(h) for h in feat_names]
gfeat_cols = [gheader.index(h) for h in feat_names]

X_pool = D[:, feat_cols]
X_guess = G[:, gfeat_cols]

# Impute missing free values with column means over both sets.
col_mean = np.nanmean(np.vstack([X_pool, X_guess]), axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
X_pool = np.where(np.isnan(X_pool), col_mean, X_pool)
X_guess = np.where(np.isnan(X_guess), col_mean, X_guess)


def engineer(X):
    idx = {h: i for i, h in enumerate(feat_names)}
    face = [h for h in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if h in idx]
    gk = [h for h in feat_names if h.startswith("GK")]
    extra = []
    if face:
        F = np.sort(X[:, [idx[h] for h in face]], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :3].mean(1), F[:, :4].mean(1), F.mean(1)]
    if gk:
        K = X[:, [idx[h] for h in gk]]
        extra += [K.mean(1), K.max(1)]
    if "Reactions" in idx and "Composure" in idx:
        extra.append((X[:, idx["Reactions"]] + X[:, idx["Composure"]]) / 2)
    A = np.sort(X, axis=1)[:, ::-1]
    extra += [A[:, :5].mean(1), A[:, :10].mean(1)]
    return np.column_stack([X] + extra)


E_pool = engineer(X_pool)
E_guess = engineer(X_guess)

# ---- choose whom to label: representative of pool + guess players ----
scaler = StandardScaler().fit(np.vstack([X_pool, X_guess]))
Sp = scaler.transform(X_pool)
Sg = scaler.transform(X_guess)
both = np.vstack([Sp, Sg])
weights = np.concatenate([np.ones(len(Sp)), np.full(len(Sg), 2.0)])  # favour guess region
km = KMeans(n_clusters=BUDGET, n_init=5, random_state=SEED).fit(both, sample_weight=weights)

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


for c in km.cluster_centers_:
    for j in np.argsort(((Sp - c) ** 2).sum(1)):
        if int(j) not in labels:
            buy(j)
            break
    if len(labels) >= BUDGET:
        break

idx = np.array(sorted(labels))
y = np.array([labels[i] for i in idx])
Xtr = E_pool[idx]
print(f"Labelled {spent()} players (budget {BUDGET}); OVR range {y.min():.0f}-{y.max():.0f}.")

# ---- model selection by leave-one-out CV ----
models = {
    "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
    "rf": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
    "gbr": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=2,
                                     subsample=0.8, random_state=SEED),
}
loo = LeaveOneOut()
cvp = {name: cross_val_predict(m, Xtr, y, cv=loo) for name, m in models.items()}

combos = {
    "ridge": {"ridge": 1.0},
    "rf": {"rf": 1.0},
    "gbr": {"gbr": 1.0},
    "ridge+rf": {"ridge": 0.5, "rf": 0.5},
    "ridge+gbr": {"ridge": 0.5, "gbr": 0.5},
    "all3": {"ridge": 1 / 3, "rf": 1 / 3, "gbr": 1 / 3},
    "ridge-heavy": {"ridge": 0.7, "gbr": 0.3},
}
print("Leave-one-out MAE on labelled players:")
best_name, best_mae = None, np.inf
for name, w in combos.items():
    p = sum(wt * cvp[m] for m, wt in w.items())
    mae = float(np.mean(np.abs(p - y)))
    print(f"  {name:>12}: {mae:.3f}")
    if mae < best_mae:
        best_name, best_mae = name, mae
print(f"Chosen model: {best_name} (LOO MAE {best_mae:.3f})")

w = combos[best_name]
pred = np.zeros(len(E_guess))
for m, wt in w.items():
    models[m].fit(Xtr, y)
    pred += wt * models[m].predict(E_guess)
pred = np.clip(pred, 1, 99)
guesses = [round(float(v), 2) for v in pred]

print(f"\nGuessed OVR for {len(guesses)} new players (first 10 shown):")
for i, g in enumerate(guesses[:10]):
    print(f"  guess row {i:>3}: OVR ~ {g:.1f}")
print(f"Mean guess {np.mean(pred):.1f}, min {pred.min():.1f}, max {pred.max():.1f}")
print(json.dumps({"guesses": guesses}))
