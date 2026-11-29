"""Step 1: find unusually good young players with at most 50 oracle labels.

Approach (active learning):
  1. Label a diverse seed set of players, chosen by farthest-point sampling
     on the standardised free columns.
  2. Repeat: fit random-forest models for OVR+ and Age- on the labelled
     players, predict both goals for the unlabelled ones, then label the
     players whose predictions look most promising.
  3. Rank the labelled players by distance to the ideal corner
     (highest OVR, youngest age) and return the best 10.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = "../../../data/scout1000.csv"
BUDGET, SEED_N, BATCH = 50, 20, 5


def load(path=PATH):
    """Return the header, the free-column matrix and the two goal column names."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    goals = [h for h in head if h.endswith("+") or h.endswith("-")]
    feats = [j for j, h in enumerate(head) if h not in goals]

    def num(s):
        try:
            return float(s)
        except ValueError:
            return np.nan

    X = np.array([[num(r[j]) for j in feats] for r in body])
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    return head, X, goals


def diverse_seed(Xs, n, rng):
    """Pick n spread-out rows by farthest-point sampling."""
    first = int(rng.integers(len(Xs)))
    chosen = [first]
    dist = np.linalg.norm(Xs - Xs[first], axis=1)
    while len(chosen) < n:
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(Xs - Xs[i], axis=1))
    return chosen


def d2h(ovr, age, lo_o, hi_o, lo_a, hi_a):
    """Distance to heaven (best OVR, youngest age); lower is better."""
    o = (np.asarray(ovr) - lo_o) / (hi_o - lo_o + 1e-9)
    a = (np.asarray(age) - lo_a) / (hi_a - lo_a + 1e-9)
    return np.sqrt(((1 - o) ** 2 + a ** 2) / 2)


def find_young_stars(k=10, budget=BUDGET, seed=0):
    """Return (top-k rows best first, all labels bought, distance-to-heaven per row)."""
    rng = np.random.default_rng(seed)
    _, X, _ = load()
    Xs = StandardScaler().fit_transform(X)
    labels = {}

    def buy(i):
        if i not in labels and spent() < budget:
            try:
                labels[i] = label(int(i))
            except BudgetSpent:
                pass

    # 1. Diverse seed set.
    for i in diverse_seed(Xs, min(SEED_N, budget), rng):
        buy(i)

    # 2. Active-learning loop: model the goals, label the most promising.
    while spent() < budget:
        idx = sorted(labels)
        y_o = np.array([labels[i]["OVR+"] for i in idx])
        y_a = np.array([labels[i]["Age-"] for i in idx])
        m_o = RandomForestRegressor(200, random_state=seed).fit(Xs[idx], y_o)
        m_a = RandomForestRegressor(200, random_state=seed).fit(Xs[idx], y_a)
        p_o, p_a = m_o.predict(Xs), m_a.predict(Xs)
        score = d2h(p_o, p_a, y_o.min(), y_o.max(), y_a.min(), y_a.max())
        score[idx] = np.inf  # never re-buy an already labelled player
        before = spent()
        for i in np.argsort(score)[:BATCH]:
            buy(int(i))
        if spent() == before:
            break

    # 3. Rank the labelled players on their true goals.
    idx = sorted(labels)
    o = np.array([labels[i]["OVR+"] for i in idx])
    a = np.array([labels[i]["Age-"] for i in idx])
    d = d2h(o, a, o.min(), o.max(), a.min(), a.max())
    order = [idx[j] for j in np.argsort(d)]
    return order[:k], labels, dict(zip(idx, d))


if __name__ == "__main__":
    picks, labels, dist = find_young_stars()
    print(f"Labelled {spent()} players. Top 10 unusually good young players:")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'d2h':>6}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {labels[i]['OVR+']:>6.1f} "
              f"{labels[i]['Age-']:>5.1f} {dist[i]:>6.3f}")
    print(json.dumps({"picks": [int(i) for i in picks]}))
