"""Step 4: flag streaming scouting reports worth a closer look, one at a time.

Approach:
  * Labels can only be bought for the 1,000 pool players, so we spend the
    50-label budget there to train surrogate models of OVR+ and Age-:
      - 30 labels on a diverse k-means sample of the free stats, so the
        models see the whole space of players;
      - 20 labels chosen actively, favouring players the current models
        think are good (high OVR, young) and are unsure about. "Worth a
        closer look" is decided in that region, so accuracy matters most there.
  * Each surrogate blends Ridge and RandomForest. Leave-one-out MAE is shown
    for reference.
  * Desirability is distance-to-heaven (d2h) on normalised predicted goals:
    maximum OVR and minimum Age. Normalisation bounds are fixed from the
    pool predictions before the stream starts.
  * Streaming rule: when a report arrives we predict its d2h. We flag it if
    the d2h falls in the best TOP_FRAC of all predictions known so far. That
    set holds the 1,000 pool players plus the reports already seen,
    including this one. The decision is made immediately and never revised.
    No future report is used.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
STREAM = "../../../data/stream_reports.csv"
BUDGET = 50
N_INIT = 30
BATCH = 5
SEED = 4
TOP_FRAC = 0.10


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
sheader, S = load(STREAM)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_names = [h for i, h in enumerate(header) if i not in goal_cols]
X_pool = D[:, [header.index(h) for h in feat_names]]

# Pool-only statistics, so nothing from future stream rows leaks in.
col_mean = np.nanmean(X_pool, axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
X_pool = np.where(np.isnan(X_pool), col_mean, X_pool)


def stream_row(r):
    x = np.array([S[r, sheader.index(h)] if h in sheader else np.nan for h in feat_names])
    return np.where(np.isnan(x), col_mean, x)


def engineer(X):
    X = np.atleast_2d(X)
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


E_pool = engineer(X_pool)
scaler = StandardScaler().fit(X_pool)
Sp = scaler.transform(X_pool)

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


def d2h(ovr, age, b):
    lo_o, hi_o, lo_a, hi_a = b
    no = np.clip((ovr - lo_o) / (hi_o - lo_o + 1e-9), 0, 1)
    na = np.clip((age - lo_a) / (hi_a - lo_a + 1e-9), 0, 1)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


def make_models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "rf": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
    }


# ---- 1) diverse initial sample ----
km = KMeans(n_clusters=N_INIT, n_init=5, random_state=SEED).fit(Sp)
for c in km.cluster_centers_:
    for j in np.argsort(((Sp - c) ** 2).sum(1)):
        if int(j) not in labels:
            buy(j)
            break

# ---- 2) active sampling toward the promising region ----
while len(labels) < BUDGET:
    idx = np.array(sorted(labels))
    Y = np.array([labels[i] for i in idx])
    mu, sd = [], []
    for k in range(2):
        rf = RandomForestRegressor(n_estimators=150, random_state=SEED + len(labels), n_jobs=-1)
        rf.fit(E_pool[idx], Y[:, k])
        pt = np.stack([t.predict(E_pool) for t in rf.estimators_])
        mu.append(pt.mean(0))
        sd.append(pt.std(0))
    b = (min(mu[0].min(), Y[:, 0].min()), max(mu[0].max(), Y[:, 0].max()),
         min(mu[1].min(), Y[:, 1].min()), max(mu[1].max(), Y[:, 1].max()))
    score = d2h(mu[0] + 0.7 * sd[0], mu[1] - 0.7 * sd[1], b)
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

idx = np.array(sorted(labels))
Y = np.array([labels[i] for i in idx])
print(f"Labelled {spent()} pool players (budget {BUDGET}).")

# ---- 3) final surrogates: Ridge + RF blend per goal ----
fitted = []
for k, name in enumerate(["OVR+", "Age-"]):
    ms = make_models()
    cv = {m: cross_val_predict(mod, E_pool[idx], Y[:, k], cv=LeaveOneOut())
          for m, mod in ms.items()}
    blend = 0.5 * cv["ridge"] + 0.5 * cv["rf"]
    print(f"  {name}: LOO MAE ridge {np.mean(np.abs(cv['ridge'] - Y[:, k])):.2f}, "
          f"rf {np.mean(np.abs(cv['rf'] - Y[:, k])):.2f}, "
          f"blend {np.mean(np.abs(blend - Y[:, k])):.2f}")
    for mod in ms.values():
        mod.fit(E_pool[idx], Y[:, k])
    fitted.append(ms)


def predict(E):
    out = []
    for ms in fitted:
        out.append(0.5 * ms["ridge"].predict(E) + 0.5 * ms["rf"].predict(E))
    return out[0], out[1]


po, pa = predict(E_pool)
# Known labels replace predictions for the pool reference distribution.
po[idx], pa[idx] = Y[:, 0], Y[:, 1]
bounds = (np.percentile(po, 1), np.percentile(po, 99),
          np.percentile(pa, 1), np.percentile(pa, 99))
history = list(d2h(po, pa, bounds))
print(f"Pool reference: {len(history)} players; flagging the best {TOP_FRAC:.0%} "
      f"(d2h cutoff starts at {np.quantile(history, TOP_FRAC):.3f}).")

# ---- 4) the stream: decide on each report as it arrives ----
flagged = []
print(f"\nStreaming {len(S)} reports:")
for r in range(len(S)):
    e = engineer(stream_row(r))
    o, a = predict(e)
    o, a = float(o[0]), float(a[0])
    s = float(d2h(np.array([o]), np.array([a]), bounds)[0])
    history.append(s)
    cut = float(np.quantile(history, TOP_FRAC))
    flag = s <= cut
    if flag:
        flagged.append(r)
        print(f"  report {r:>3}: OVR~{o:5.1f} Age~{a:4.1f} d2h {s:.3f} "
              f"<= {cut:.3f}  -> CLOSER LOOK")

print(f"\nFlagged {len(flagged)} of {len(S)} reports for a closer look.")
print(json.dumps({"flagged": flagged}))
