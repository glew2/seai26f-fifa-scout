"""
step1.py - "Find me unusually good young players"

Approach (budget-aware active learning):
  1. Read the free columns for all 1,000 players and standardise them.
  2. Spend 20 labels on a diverse seed set (k-means centroids' nearest players).
  3. Repeat in batches: fit tree ensembles that predict OVR+ and Age- from the
     free columns. Score every unlabelled player by an optimistic (UCB)
     "distance to heaven" (high OVR, low age). Label the most promising ones.
  4. Final picks: labelled players ranked by their TRUE distance to heaven.
     Every pick is backed by a bought label, not a guess.
"""
import csv
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
SEED_N = 20
BATCH = 5
RNG = 42


def find_csv():
    rel = os.path.join("..", "..", "..", "data", "scout1000.csv")
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    free_idx = [i for i in range(len(header)) if i not in goal_idx]
    X = np.array(
        [[float(r[i]) if r[i].strip() not in ("", "?") else np.nan for i in free_idx]
         for r in data],
        dtype=float,
    )
    col_med = np.nanmedian(X, axis=0)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = col_med[nan_c]
    return header, [header[i] for i in free_idx], X


class Labeller:
    def __init__(self):
        self.y = {}  # row -> (ovr, age)

    def get(self, i):
        i = int(i)
        if i in self.y:
            return self.y[i]
        if len(self.y) >= BUDGET:
            return None
        try:
            r = label(i)
        except BudgetSpent:
            return None
        self.y[i] = (float(r["OVR+"]), float(r["Age-"]))
        return self.y[i]


def d2h(ovr, age, lo_o, hi_o, lo_a, hi_a):
    """Distance to heaven: 0 = best OVR and youngest age (normalised)."""
    no = (np.asarray(ovr) - lo_o) / max(hi_o - lo_o, 1e-9)
    na = (np.asarray(age) - lo_a) / max(hi_a - lo_a, 1e-9)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


def main():
    path = find_csv()
    header, free_names, X = load(path)
    n = len(X)
    print(f"Loaded {n} players, {len(free_names)} free columns from {path}")
    Xs = StandardScaler().fit_transform(X)

    lab = Labeller()

    # ---- 1. diverse seed set ----
    km = KMeans(n_clusters=SEED_N, n_init=4, random_state=RNG).fit(Xs)
    seeds = []
    for c in km.cluster_centers_:
        order = np.argsort(((Xs - c) ** 2).sum(1))
        for j in order:
            if int(j) not in seeds:
                seeds.append(int(j))
                break
    for j in seeds:
        lab.get(j)
    print(f"Seed labels bought: {len(lab.y)}")

    # ---- 2. active learning loop ----
    it = 0
    while len(lab.y) < BUDGET:
        it += 1
        idx = np.array(sorted(lab.y))
        Y = np.array([lab.y[i] for i in idx])
        preds = []
        for k in range(2):
            m = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=1,
                                    random_state=RNG + it, n_jobs=-1)
            m.fit(Xs[idx], Y[:, k])
            per_tree = np.stack([t.predict(Xs) for t in m.estimators_])
            preds.append((per_tree.mean(0), per_tree.std(0)))
        (mo, so), (ma, sa) = preds
        lo_o, hi_o = min(mo.min(), Y[:, 0].min()), max(mo.max(), Y[:, 0].max())
        lo_a, hi_a = min(ma.min(), Y[:, 1].min()), max(ma.max(), Y[:, 1].max())
        # optimism shrinks as budget is used up
        kappa = 1.0 * (1 - len(lab.y) / BUDGET) + 0.2
        score = d2h(mo + kappa * so, ma - kappa * sa, lo_o, hi_o, lo_a, hi_a)
        score[idx] = np.inf
        take = min(BATCH, BUDGET - len(lab.y))
        chosen = [int(j) for j in np.argsort(score)[:take]]
        got = [lab.get(j) for j in chosen]
        print(f"Iter {it}: labelled {chosen} -> "
              + ", ".join(f"(OVR {g[0]:.0f}, Age {g[1]:.0f})" for g in got if g))
        if any(g is None for g in got):
            break

    # ---- 3. final ranking on true labels ----
    idx = np.array(sorted(lab.y))
    Y = np.array([lab.y[i] for i in idx])
    lo_o, hi_o = Y[:, 0].min(), Y[:, 0].max()
    lo_a, hi_a = Y[:, 1].min(), Y[:, 1].max()
    d = d2h(Y[:, 0], Y[:, 1], lo_o, hi_o, lo_a, hi_a)
    order = np.argsort(d)
    picks = [int(idx[o]) for o in order[:10]]

    print(f"\nLabels spent: {spent()} / {BUDGET}")
    print("Top 10 unusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'Age':>5} {'d2h':>6}")
    for r, o in enumerate(order[:10], 1):
        print(f"{r:>4} {int(idx[o]):>5} {Y[o,0]:>5.0f} {Y[o,1]:>5.0f} {d[o]:>6.3f}")

    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
