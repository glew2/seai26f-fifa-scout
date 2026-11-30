"""Step 1: find unusually good young players (high OVR+, low Age-) with <= 50 labels."""
import csv
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from oracle import label, spent

PATH = "../../../data/scout1000.csv"
BUDGET = 50


def load(path=PATH):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    feats = [c for c in header if c not in goals]
    data = np.array([[float(v) if v not in ("?", "") else np.nan for v in r] for r in rows[1:]])
    X = data[:, [header.index(c) for c in feats]]
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    return X, feats


def score(ovr, age, ref_ovr, ref_age):
    """Goodness: standardized OVR (higher better) minus standardized Age (younger better)."""
    return (ovr - ref_ovr.mean()) / (ref_ovr.std() + 1e-9) - (age - ref_age.mean()) / (ref_age.std() + 1e-9)


def find_good_young(X, budget=BUDGET, n_init=20, batch=5, seed=0):
    Xs = StandardScaler().fit_transform(X)
    labels = {}

    def buy(i):
        if i not in labels and spent() < budget:
            r = label(int(i))
            labels[int(i)] = (r["OVR+"], r["Age-"])

    # Diverse initial sample: the player nearest each k-means centre.
    km = KMeans(n_clusters=n_init, n_init=10, random_state=seed).fit(Xs)
    for c in km.cluster_centers_:
        buy(int(np.argmin(((Xs - c) ** 2).sum(1))))

    # Active rounds: label unlabelled players with highest upper-confidence score.
    while len(labels) < budget:
        idx = np.array(list(labels))
        y = np.array([labels[i] for i in idx])
        preds = []
        for k in range(2):
            rf = RandomForestRegressor(n_estimators=200, random_state=seed, min_samples_leaf=2).fit(Xs[idx], y[:, k])
            t = np.stack([e.predict(Xs) for e in rf.estimators_])
            preds.append((t.mean(0), t.std(0)))
        (mo, so), (ma, sa) = preds
        ucb = score(mo + so, ma - sa, y[:, 0], y[:, 1])
        ucb[idx] = -np.inf
        for i in np.argsort(-ucb)[: min(batch, budget - len(labels))]:
            buy(int(i))

    idx = np.array(list(labels))
    y = np.array([labels[i] for i in idx])
    s = score(y[:, 0], y[:, 1], y[:, 0], y[:, 1])
    order = np.argsort(-s)
    return [(int(idx[j]), y[j, 0], y[j, 1], float(s[j])) for j in order]


if __name__ == "__main__":
    X, feats = load()
    ranked = find_good_young(X)
    print(f"Labelled {spent()} players. Top 10 good young players:")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, o, a, s in ranked[:10]:
        print(f"{r:>5} {o:>6.1f} {a:>5.1f} {s:>7.2f}")
    print(json.dumps({"picks": [r for r, *_ in ranked[:10]]}))
