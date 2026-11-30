"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 labels."""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_INIT = 15
BATCH = 5
SEED = 0


def load(path=DATA):
    """Return header, free-column names, free-feature matrix and goal column names."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    free = [c for c in header if c not in goals]
    idx = [header.index(c) for c in free]
    X = np.array([[float(r[i]) for i in idx] for r in body])
    return header, free, X, goals


class Labeller:
    """Caches oracle answers so repeated asks are free and never exceed the budget."""

    def __init__(self, budget=BUDGET):
        self.budget = budget
        self.cache = {}

    def get(self, i):
        i = int(i)
        if i not in self.cache:
            if spent() >= self.budget:
                raise BudgetSpent("budget exhausted")
            self.cache[i] = label(i)
        return self.cache[i]

    def left(self):
        return self.budget - spent()


def heaven_distance(ovr, age, bounds):
    """Distance to the ideal point (max OVR, min age) after min-max normalisation; lower is better."""
    (olo, ohi), (alo, ahi) = bounds
    o = (np.asarray(ovr) - olo) / max(ohi - olo, 1e-9)
    a = (np.asarray(age) - alo) / max(ahi - alo, 1e-9)
    return np.sqrt(((1 - o) ** 2 + a ** 2) / 2)


def bounds_of(ovr, age):
    return (min(ovr), max(ovr)), (min(age), max(age))


def initial_rows(Xs, k=N_INIT, seed=SEED):
    """Diverse starting sample: the player nearest each k-means centre."""
    km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Xs)
    picks = []
    for c in km.cluster_centers_:
        order = np.argsort(((Xs - c) ** 2).sum(1))
        picks.append(next(int(i) for i in order if int(i) not in picks))
    return picks


def forest_predict(Xs, rows, y, seed=SEED):
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    rf.fit(Xs[rows], y)
    per_tree = np.stack([t.predict(Xs) for t in rf.estimators_])
    return per_tree.mean(0), per_tree.std(0)


def active_search(Xs, lab, n_init=N_INIT, batch=BATCH, kappa=1.0):
    """Label a diverse start, then repeatedly label the most promising (optimistic) players."""
    for i in initial_rows(Xs, n_init):
        if lab.left() <= 0:
            break
        lab.get(i)
    while lab.left() > 0:
        rows = list(lab.cache)
        ovr = np.array([lab.cache[i]["OVR+"] for i in rows])
        age = np.array([lab.cache[i]["Age-"] for i in rows])
        mo, so = forest_predict(Xs, rows, ovr)
        ma, sa = forest_predict(Xs, rows, age)
        b = bounds_of(np.r_[ovr, mo], np.r_[age, ma])
        # optimistic estimate: better OVR and younger age by kappa std
        acq = heaven_distance(mo + kappa * so, ma - kappa * sa, b)
        acq[rows] = np.inf
        for i in np.argsort(acq)[: min(batch, lab.left())]:
            lab.get(i)
    return lab.cache


def rank_labelled(cache, top=10):
    rows = list(cache)
    ovr = np.array([cache[i]["OVR+"] for i in rows])
    age = np.array([cache[i]["Age-"] for i in rows])
    d = heaven_distance(ovr, age, bounds_of(ovr, age))
    order = np.argsort(d)
    return [(rows[j], ovr[j], age[j], d[j]) for j in order[:top]]


def main():
    _, free, X, goals = load()
    Xs = StandardScaler().fit_transform(X)
    lab = Labeller()
    cache = active_search(Xs, lab)
    best = rank_labelled(cache)
    print(f"Players: {len(X)}, free columns: {len(free)}, goals: {goals}, labels used: {spent()}")
    print("Unusually good young players (lower distance-to-ideal is better):")
    print(f"{'rank':>4} {'row':>5} {'OVR+':>6} {'Age-':>5} {'dist':>6}")
    for r, (i, o, a, d) in enumerate(best, 1):
        print(f"{r:>4} {i:>5} {o:>6.1f} {a:>5.1f} {d:>6.3f}")
    print(json.dumps({"picks": [int(b[0]) for b in best]}))


if __name__ == "__main__":
    main()
