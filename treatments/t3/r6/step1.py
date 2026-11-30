"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 labels."""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
INITIAL = 20
BATCH = 2
SEED = 1


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    cols = [j for j, name in enumerate(header) if not name.endswith(("+", "-"))]
    X = np.full((len(body), len(cols)), np.nan)
    for i, row in enumerate(body):
        for k, j in enumerate(cols):
            if row[j].strip() not in ("", "?"):
                X[i, k] = float(row[j])
    medians = np.nanmedian(X, axis=0)
    return np.where(np.isnan(X), medians, X)


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def scores(ovr, age, known):
    """Closeness to the ideal player (best OVR, youngest): 1 is ideal, 0 is worst."""
    o = [v["OVR+"] for v in known.values()]
    a = [v["Age-"] for v in known.values()]
    good = (ovr - min(o)) / ((max(o) - min(o)) or 1)
    old = (age - min(a)) / ((max(a) - min(a)) or 1)
    return 1 - np.sqrt(((1 - good) ** 2 + old ** 2) / 2)


def initial_rows(X):
    """Spread the first labels over different kinds of player."""
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    km = KMeans(n_clusters=INITIAL, n_init=10, random_state=SEED).fit(Z)
    dist = km.transform(Z)
    return [int(np.argmin(dist[:, c])) for c in range(INITIAL)]


def acquire(X, known):
    """Label the players whose optimistic predicted score is highest."""
    while len(known) < BUDGET and spent() < BUDGET:
        ids = list(known)
        trees = {}
        for goal in ("OVR+", "Age-"):
            model = RandomForestRegressor(
                n_estimators=100, max_features=0.5, random_state=SEED + len(ids))
            model.fit(X[ids], [known[i][goal] for i in ids])
            trees[goal] = np.array([t.predict(X) for t in model.estimators_])
        s = scores(trees["OVR+"], trees["Age-"], known)
        optimism = s.mean(axis=0) + s.std(axis=0)
        optimism[ids] = -np.inf
        take = min(BATCH, BUDGET - len(known), BUDGET - spent())
        for i in np.argsort(-optimism)[:take]:
            if not buy(int(i), known):
                return


def main():
    X = load(DATA)
    known = {}
    for i in initial_rows(X):
        if not buy(i, known):
            break
    acquire(X, known)
    if not known:
        print("No labels available.")
        print(json.dumps({"picks": []}))
        return

    ids = list(known)
    ovr = np.array([known[i]["OVR+"] for i in ids])
    age = np.array([known[i]["Age-"] for i in ids])
    score = scores(ovr, age, known)

    # Typical OVR at each age, as a straight line through the labelled players.
    # The sample leans towards good young players, so this baseline is only a guide.
    slope, base = np.polyfit(age, ovr, 1) if len(set(age)) > 1 else (0.0, ovr.mean())
    edge = ovr - (slope * age + base)

    order = np.argsort(-score)[:10]
    print(f"Labelled {len(ids)} of {len(X)} players.")
    print("Best young players found (ranked by closeness to 'top rating, youngest age'):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'age':>4} {'score':>6} {'OVR vs age trend':>17}")
    for rank, k in enumerate(order, 1):
        print(f"{rank:>4} {ids[k]:>5} {ovr[k]:>5.0f} {age[k]:>4.0f} "
              f"{score[k]:>6.3f} {edge[k]:>+17.1f}")
    print("These are the best among the labelled players, not a proof over all players.")
    print(json.dumps({"picks": [int(ids[k]) for k in order]}))


if __name__ == "__main__":
    main()
