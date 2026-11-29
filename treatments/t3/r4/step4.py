"""step4.py - Flag new scouting reports worth a closer look, one at a time.

"Worth a closer look" means the same thing as in step 1: a player who looks good
(high OVR+) and young (low Age-).

Approach (label budget: 50 players, all from scout1000.csv):
  1. Read the free columns of the pool, add position-agnostic features, and standardise.
     Only the pool is used for this, because stream reports are not seen in advance.
  2. Choose labels in two stages:
       - 30 diverse seeds: the pool player nearest each k-means centre.
       - 20 active-learning picks near the flagging boundary, where a wrong call
         is most likely.
  3. Fit ridge + random-forest models (averaged) for OVR+ and Age-.
     Score = z(OVR) - z(Age), using the means and spreads of the labelled players.
  4. Stream: read reports in file order and score each one when it arrives.
     A report is flagged if its score reaches the 80th percentile of the reference
     scores, which are the pool predictions plus the reports seen so far.
     Each decision uses only the pool, the labels, and earlier reports.
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
SEED_N = 30
BATCH = 5
RNG = 0
FLAG_Q = 80  # flag reports scoring in the top 20%
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(v):
    try:
        return float(v)
    except ValueError:
        return np.nan


def read_header_and_rows(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def feature_names(header):
    return [h for h in header if not (h.endswith("+") or h.endswith("-"))]


def row_to_vec(row, header, feats):
    pos = {h: k for k, h in enumerate(header)}
    return np.array([num(row[pos[f]]) if f in pos and pos[f] < len(row) else np.nan
                     for f in feats], dtype=float)


def engineer(X, feats):
    pos = {f: k for k, f in enumerate(feats)}
    extra = []
    face = [pos[f] for f in FACE if f in pos]
    if face:
        s = -np.sort(-X[:, face], axis=1)
        extra.append(s)
        extra.append(s[:, :3].mean(1, keepdims=True))
    gk = [pos[f] for f in GK if f in pos]
    if gk:
        extra.append(X[:, gk].max(1, keepdims=True))
        extra.append(X[:, gk].mean(1, keepdims=True))
    return np.hstack([X] + extra) if extra else X


labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


class Model:
    """Average of ridge and random forest; the forest also gives an uncertainty."""

    def fit(self, X, y):
        self.r = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(X, y)
        self.f = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                       random_state=RNG).fit(X, y)
        return self

    def predict(self, X, with_std=False):
        X = np.atleast_2d(X)
        trees = np.stack([t.predict(X) for t in self.f.estimators_])
        m = 0.5 * (self.r.predict(X) + trees.mean(0))
        return (m, trees.std(0)) if with_std else m


def fit_models(Ps):
    idx = np.array(sorted(labels))
    yo = np.array([labels[i]["OVR+"] for i in idx], dtype=float)
    ya = np.array([labels[i]["Age-"] for i in idx], dtype=float)
    mo = Model().fit(Ps[idx], yo)
    ma = Model().fit(Ps[idx], ya)
    return mo, ma, yo, ya


def make_scorer(yo, ya):
    mo_, so_ = yo.mean(), max(yo.std(), 1e-9)
    ma_, sa_ = ya.mean(), max(ya.std(), 1e-9)
    return lambda o, a: (o - mo_) / so_ - (a - ma_) / sa_


def main():
    header, prow = read_header_and_rows(PATH)
    feats = feature_names(header)
    P = np.array([row_to_vec(r, header, feats) for r in prow])
    col_mean = np.nanmean(P, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)

    def clean(X):
        X = X.copy()
        r, c = np.where(np.isnan(X))
        X[r, c] = col_mean[c]
        return X

    P = engineer(clean(P), feats)
    scaler = StandardScaler().fit(P)
    Ps = scaler.transform(P)
    print(f"Pool: {len(Ps)} players, {Ps.shape[1]} features.")

    # 1. Diverse seeds.
    km = KMeans(n_clusters=min(SEED_N, len(Ps)), n_init=5, random_state=RNG).fit(Ps)
    for c in km.cluster_centers_:
        d = np.linalg.norm(Ps - c, axis=1)
        for j in np.argsort(d):
            if int(j) not in labels:
                buy(j)
                break
    print(f"Seed labels bought: {spent()}")

    # 2. Active learning near the flag boundary.
    while spent() < BUDGET:
        mo, ma, yo, ya = fit_models(Ps)
        score = make_scorer(yo, ya)
        po, so = mo.predict(Ps, with_std=True)
        pa, sa = ma.predict(Ps, with_std=True)
        s = score(po, pa)
        unc = np.sqrt((so / max(yo.std(), 1e-9)) ** 2 + (sa / max(ya.std(), 1e-9)) ** 2)
        thr = np.percentile(s, FLAG_Q)
        # Prefer players close to the threshold with high uncertainty.
        crit = np.abs(s - thr) / (unc + 1e-6)
        order = [int(j) for j in np.argsort(crit) if int(j) not in labels]
        got = 0
        for j in order[:min(BATCH, BUDGET - spent())]:
            if buy(j):
                got += 1
        if got == 0:
            break
    print(f"Labels bought: {spent()} / {BUDGET}")

    mo, ma, yo, ya = fit_models(Ps)
    score = make_scorer(yo, ya)
    pool_scores = list(score(mo.predict(Ps), ma.predict(Ps)))
    print(f"Labelled OVR {yo.min():.0f}..{yo.max():.0f}, Age {ya.min():.0f}..{ya.max():.0f}")
    print(f"Initial flag threshold (pool {FLAG_Q}th pct): "
          f"{np.percentile(pool_scores, FLAG_Q):.3f}")

    # 3. Stream: decide on each report as it arrives.
    sheader, srows = read_header_and_rows(STREAM_PATH)
    reference = list(pool_scores)
    flagged = []
    print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>7} {'thr':>7}  decision")
    for r, row in enumerate(srows):
        x = row_to_vec(row, sheader, feats).reshape(1, -1)
        xs = scaler.transform(engineer(clean(x), feats))
        o = float(mo.predict(xs)[0])
        a = float(ma.predict(xs)[0])
        sc = float(score(o, a))
        thr = float(np.percentile(reference, FLAG_Q))
        flag = sc >= thr
        if flag:
            flagged.append(r)
        if flag or r < 10:
            print(f"{r:>4} {o:>8.1f} {a:>8.1f} {sc:>7.3f} {thr:>7.3f}  "
                  f"{'LOOK CLOSER' if flag else 'pass'}")
        reference.append(sc)  # this report becomes part of what has been seen

    print(f"\nReports processed: {len(srows)}; flagged: {len(flagged)}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
