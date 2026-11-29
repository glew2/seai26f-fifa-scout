"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 oracle labels."""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent

PATH = "../../../data/scout1000.csv"
BUDGET = 50
N_INIT = 20
BATCH = 5
SEED = 0


def load(path=PATH):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    feats = [c for c in header if c not in goals]
    idx = [header.index(c) for c in feats]
    X = np.array([[float(r[j]) if r[j] not in ("?", "") else np.nan for j in idx] for r in data])
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    return X, feats


class Labeller:
    def __init__(self, budget=BUDGET):
        self.budget, self.y = budget, {}

    def get(self, i):
        i = int(i)
        if i not in self.y:
            if spent() >= self.budget:
                raise RuntimeError("budget exhausted")
            r = label(i)
            self.y[i] = (float(r["OVR+"]), float(r["Age-"]))
        return self.y[i]


def scores(ovr, age, ref_ovr, ref_age):
    """Higher is better: standardized OVR minus standardized age."""
    return (ovr - ref_ovr.mean()) / (ref_ovr.std() + 1e-9) - (age - ref_age.mean()) / (ref_age.std() + 1e-9)


def fit_predict(Xs, lab):
    ids = np.array(sorted(lab.y))
    Y = np.array([lab.y[i] for i in ids])
    preds = []
    for k in range(2):
        m = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        m.fit(Xs[ids], Y[:, k])
        preds.append(np.stack([t.predict(Xs) for t in m.estimators_]))  # trees x n
    s = scores(preds[0], preds[1], Y[:, 0], Y[:, 1])
    return ids, Y, s.mean(0), s.std(0)


def find_young_stars(k=10, budget=BUDGET):
    X, _ = load()
    Xs = StandardScaler().fit_transform(X)
    lab = Labeller(budget)

    # 1) diverse seed set: player nearest to each k-means centre
    km = KMeans(n_clusters=N_INIT, n_init=10, random_state=SEED).fit(Xs)
    for c in km.cluster_centers_:
        order = np.argsort(((Xs - c) ** 2).sum(1))
        lab.get(next(i for i in order if int(i) not in lab.y))

    # 2) optimistic (UCB) acquisition of promising players
    while len(lab.y) < budget:
        ids, Y, mu, sd = fit_predict(Xs, lab)
        ucb = mu + sd
        ucb[ids] = -np.inf
        for i in np.argsort(-ucb)[: min(BATCH, budget - len(lab.y))]:
            lab.get(i)

    # 3) rank: labelled players by true score, unlabelled by predicted mean
    ids, Y, mu, _ = fit_predict(Xs, lab)
    final = mu.copy()
    final[ids] = scores(Y[:, 0], Y[:, 1], Y[:, 0], Y[:, 1])
    # prefer verified players: give labelled ones a small bonus over pure predictions
    final[ids] += 0.25
    picks = [int(i) for i in np.argsort(-final)[:k]]
    return picks, lab


if __name__ == "__main__":
    picks, lab = find_young_stars()
    print(f"Labelled {spent()} players.")
    print("Top young talents (row, OVR+, Age-):")
    for r in picks:
        if r in lab.y:
            o, a = lab.y[r]
            print(f"  row {r:4d}  OVR {o:5.1f}  Age {a:4.1f}")
        else:
            print(f"  row {r:4d}  (predicted, not labelled)")
    print(json.dumps({"picks": picks}))
