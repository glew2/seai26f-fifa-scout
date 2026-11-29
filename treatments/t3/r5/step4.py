"""step4.py - Flag new scouting reports worth a closer look, one at a time.

OVR+ and Age- are hidden. Only scout1000.csv players can be labelled (max 50).
Stream reports cannot be labelled and are judged online, in file order.

Plan:
  1. Read the free columns of scout1000.csv and add role-aware features
     (best face stat, top-3 mean, goalkeeper mean, and so on).
  2. Spend the 50 labels on scout players only. Future reports are never used
     to choose labels.
       - 20 labels go to a diverse k-means sample.
       - 30 labels go to active learning batches that favour players who may
         be unusually good and young.
  3. Fit a random forest + ridge blend for OVR+ and for Age-.
  4. Compute the "goodness" of a player as 1 minus the distance to the ideal
     point (highest OVR, youngest age), as in step 1. Set the flag threshold at
     the 90th percentile of predicted goodness over the 1,000 scout players.
  5. Stream the reports one at a time. Predict goodness and flag the report if
     it beats the threshold. After 30 reports, the threshold also blends in the
     90th percentile of the reports seen so far, so it adapts to the stream.
     Each decision uses only scout data, the labels, and earlier reports.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
N_INIT = 20
BATCH = 5
SEED = 0
TOP_FRAC = 0.10
WARMUP = 30
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path, names=None):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    if names is None:
        names = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[to_float(r[pos[c]]) if c in pos and pos[c] < len(r) else np.nan
                   for c in names] for r in rows[1:]], dtype=float)
    return names, X


def engineer(X, names):
    def cols(lst):
        return [names.index(c) for c in lst if c in names]

    extra = []
    fc = cols(FACE)
    F = None
    if fc:
        F = np.sort(X[:, fc], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :2].mean(1), F[:, :3].mean(1), F.mean(1)]
    gc = cols(GK)
    if gc:
        g = X[:, gc].mean(1)
        extra += [g, np.maximum(g, F[:, :3].mean(1) if F is not None else g)]
    oc = [i for i, c in enumerate(names) if c not in FACE and c not in GK
          and c not in ("Weak foot", "Skill moves")]
    if oc:
        O = np.sort(X[:, oc], axis=1)[:, ::-1]
        extra += [O[:, :10].mean(1), O[:, :15].mean(1)]
    rc = cols(["Reactions", "Composure"])
    if rc:
        extra.append(X[:, rc].mean(1))
    return np.column_stack([X] + extra) if extra else X


def main():
    names, X = load(PATH)
    _, S = load(STREAM_PATH, names)
    n = len(X)
    print(f"Loaded {n} scout players ({len(names)} free columns) and {len(S)} stream reports.")

    # Fill missing values with scout column means (scout data only).
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    for A in (X, S):
        r, c = np.where(np.isnan(A))
        A[r, c] = mu[c]

    XF = engineer(X, names)
    scaler = StandardScaler().fit(XF)  # fitted on scout data only
    Xs = scaler.transform(XF)

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(r.get("OVR+")), to_float(r.get("Age-"))
        if np.isnan(o) or np.isnan(a):
            return False
        labels[i] = (o, a)
        return True

    def fit_models(idx):
        yo = np.array([labels[i][0] for i in idx])
        ya = np.array([labels[i][1] for i in idx])
        out = {}
        for key, y in (("o", yo), ("a", ya)):
            rf = RandomForestRegressor(n_estimators=200, random_state=SEED,
                                       min_samples_leaf=2, n_jobs=-1).fit(Xs[idx], y)
            rg = make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xs[idx], y)
            out[key] = (rf, rg)
        return out, yo, ya

    def predict(models, Z):
        res = {}
        for key, (rf, rg) in models.items():
            trees = np.stack([t.predict(Z) for t in rf.estimators_])
            m = 0.5 * trees.mean(0) + 0.5 * rg.predict(Z)
            res[key] = (m, trees.std(0))
        return res

    def goodness(ovr, age, lo_o, hi_o, lo_a, hi_a):
        on = (ovr - lo_o) / max(hi_o - lo_o, 1e-9)
        an = (age - lo_a) / max(hi_a - lo_a, 1e-9)
        return 1.0 - np.sqrt(((1 - on) ** 2 + an ** 2) / 2)

    # --- Starting sample: diverse k-means centres ---
    km = KMeans(n_clusters=N_INIT, n_init=10, random_state=SEED).fit(Xs)
    for c in km.cluster_centers_:
        d = ((Xs - c) ** 2).sum(1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Starting sample labelled: {spent()}")

    # --- Active learning toward good young players ---
    while spent() < BUDGET:
        idx = np.array(sorted(labels))
        models, yo, ya = fit_models(idx)
        p = predict(models, Xs)
        mo, so = p["o"]
        ma, sa = p["a"]
        lo_o, hi_o = min(yo.min(), mo.min()), max(yo.max(), mo.max())
        lo_a, hi_a = min(ya.min(), ma.min()), max(ya.max(), ma.max())
        k = 1.0 * (1 - spent() / BUDGET) + 0.3
        acq = goodness(mo + k * so, ma - k * sa, lo_o, hi_o, lo_a, hi_a)
        acq[idx] = -np.inf
        bought = 0
        for i in np.argsort(-acq):
            if bought >= BATCH or spent() >= BUDGET:
                break
            if buy(i):
                bought += 1
        if bought == 0:
            break
        print(f"Labelled so far: {spent()}")
    print(f"Labels used: {spent()} / {BUDGET}")

    # --- Final models and threshold from scout data ---
    idx = np.array(sorted(labels))
    models, yo, ya = fit_models(idx)
    lo_o, hi_o = yo.min(), yo.max()
    lo_a, hi_a = ya.min(), ya.max()
    p = predict(models, Xs)
    g_scout = goodness(p["o"][0], p["a"][0], lo_o, hi_o, lo_a, hi_a)
    base_thr = float(np.quantile(g_scout, 1 - TOP_FRAC))
    print(f"Scout-based threshold (top {TOP_FRAC:.0%} predicted goodness): {base_thr:.3f}")

    # --- Stream: decide one report at a time ---
    flagged = []
    seen_g = []
    print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'good':>6} {'thr':>6}  decision")
    for j in range(len(S)):
        z = scaler.transform(engineer(S[j:j + 1], names))
        pj = predict(models, z)
        o, a = float(pj["o"][0][0]), float(pj["a"][0][0])
        g = float(goodness(o, a, lo_o, hi_o, lo_a, hi_a))
        thr = base_thr
        if len(seen_g) >= WARMUP:
            w = min(len(seen_g) / 100.0, 0.5)
            thr = (1 - w) * base_thr + w * float(np.quantile(seen_g, 1 - TOP_FRAC))
        flag = g >= thr
        if flag:
            flagged.append(j)
        seen_g.append(g)
        print(f"{j:>4} {o:>8.1f} {a:>8.1f} {g:>6.3f} {thr:>6.3f}  "
              f"{'LOOK CLOSER' if flag else '-'}")

    print(f"\nFlagged {len(flagged)} of {len(S)} reports as worth a closer look.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
