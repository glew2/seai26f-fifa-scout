"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 oracle labels."""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SEED = 20
BATCH = 5
GOALS = {"OVR+": 1, "Age-": -1}  # +1 maximize, -1 minimize


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    free = [j for j, h in enumerate(header) if h not in GOALS]
    X = np.array([[float(r[j]) for j in free] for r in rows[1:]])
    return header, [header[j] for j in free], X


def get(labels, i):
    if i not in labels:
        labels[i] = label(i)
    return labels[i]


def utility(ovr, age, ref_ovr, ref_age):
    """Higher is better: standardized OVR minus standardized Age."""
    return (ovr - ref_ovr.mean()) / (ref_ovr.std() + 1e-9) - (age - ref_age.mean()) / (ref_age.std() + 1e-9)


def pareto_ranks(ovr, age):
    """Non-dominated sorting rank (0 = Pareto front) for maximize OVR, minimize Age."""
    n = len(ovr)
    ranks = np.full(n, -1)
    remaining = set(range(n))
    r = 0
    while remaining:
        front = [i for i in remaining
                 if not any(ovr[j] >= ovr[i] and age[j] <= age[i] and (ovr[j] > ovr[i] or age[j] < age[i])
                            for j in remaining)]
        for i in front:
            ranks[i] = r
        remaining -= set(front)
        r += 1
    return ranks


def active_search(X, budget=BUDGET, n_seed=N_SEED, batch=BATCH, seed=0):
    Xs = StandardScaler().fit_transform(X)
    labels = {}
    # Diverse seed: the player closest to each k-means centre.
    km = KMeans(n_clusters=n_seed, n_init=10, random_state=seed).fit(Xs)
    for c in km.cluster_centers_:
        for i in np.argsort(((Xs - c) ** 2).sum(1)):
            if int(i) not in labels:
                get(labels, int(i))
                break
    # Model-guided acquisition (optimistic: mean + spread across trees).
    while len(labels) < budget:
        idx = np.array(sorted(labels))
        y_ovr = np.array([labels[i]["OVR+"] for i in idx])
        y_age = np.array([labels[i]["Age-"] for i in idx])
        preds = []
        for y in (y_ovr, y_age):
            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed).fit(Xs[idx], y)
            per_tree = np.stack([t.predict(Xs) for t in rf.estimators_])
            preds.append((per_tree.mean(0), per_tree.std(0)))
        (m_o, s_o), (m_a, s_a) = preds
        ucb = utility(m_o + s_o, m_a - s_a, y_ovr, y_age)
        ucb[idx] = -np.inf
        for i in np.argsort(-ucb)[: min(batch, budget - len(labels))]:
            get(labels, int(i))
    return labels


def rank_labelled(labels):
    idx = np.array(sorted(labels))
    ovr = np.array([labels[i]["OVR+"] for i in idx])
    age = np.array([labels[i]["Age-"] for i in idx])
    u = utility(ovr, age, ovr, age)
    pr = pareto_ranks(ovr, age)
    order = sorted(range(len(idx)), key=lambda k: (pr[k], -u[k]))
    return [(int(idx[k]), ovr[k], age[k], int(pr[k]), u[k]) for k in order]


def main():
    _, _, X = load()
    labels = active_search(X)
    ranked = rank_labelled(labels)
    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5} {'front':>6} {'score':>7}")
    for row, o, a, pr, u in ranked[:10]:
        print(f"{row:>5} {o:>5.0f} {a:>5.0f} {pr:>6} {u:>7.2f}")
    print(json.dumps({"picks": [r[0] for r in ranked[:10]]}))


if __name__ == "__main__":
    main()
