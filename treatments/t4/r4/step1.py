"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 labels."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from oracle import label, spent

PATH = "../../../data/scout1000.csv"
BUDGET, SEED_N, BATCH = 50, 15, 5


def load(path=PATH):
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.genfromtxt(path, delimiter=",", skip_header=1, missing_values="?", filling_values=np.nan)
    goals = [i for i, h in enumerate(header) if h.endswith(("+", "-"))]
    feats = [i for i in range(len(header)) if i not in goals]
    return header, data[:, feats], [header[i] for i in goals]


def get_labels(rows, known):
    for r in rows:
        if r not in known and spent() < BUDGET:
            known[r] = label(int(r))
    return known


def score(ovr, age, ref):
    # Standardised goodness: high OVR, low age (scaled on the labelled sample).
    return (ovr - ref[0].mean()) / (ref[0].std() + 1e-9) - (age - ref[1].mean()) / (ref[1].std() + 1e-9)


def fit_predict(X, known):
    rows = sorted(known)
    y = np.array([[known[r]["OVR+"], known[r]["Age-"]] for r in rows])
    preds = []
    for k in range(2):
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=k).fit(X[rows], y[:, k])
        preds.append(np.stack([t.predict(X) for t in rf.estimators_]))
    s = score(preds[0], preds[1], y.T)  # per-tree score
    return s.mean(0), s.std(0), y


def scout(X):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    known = {}
    # Diverse seed: the player nearest each k-means centre.
    km = KMeans(n_clusters=SEED_N, n_init=10, random_state=0).fit(Xs)
    seeds = {int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_}
    get_labels(seeds, known)
    # Active rounds: label players with highest upper confidence bound on the goodness score.
    while spent() < BUDGET:
        mu, sd, _ = fit_predict(Xs, known)
        ucb = mu + sd
        ucb[list(known)] = -np.inf
        get_labels(np.argsort(-ucb)[:BATCH], known)
    rows = sorted(known)
    y = np.array([[known[r]["OVR+"], known[r]["Age-"]] for r in rows])
    true_s = score(y[:, 0], y[:, 1], y.T)
    order = np.argsort(-true_s)
    return [(rows[i], y[i, 0], y[i, 1], true_s[i]) for i in order[:10]]


if __name__ == "__main__":
    header, X, goals = load()
    print(f"Loaded {X.shape[0]} players, {X.shape[1]} free features; goals: {goals}")
    best = scout(X)
    print(f"Labels used: {spent()}")
    print("Top 10 unusually good young players (row, OVR+, Age-, score):")
    for r, o, a, s in best:
        print(f"  row {r:4d}  OVR {o:5.1f}  Age {a:4.1f}  score {s:+.2f}")
    print(json.dumps({"picks": [int(r) for r, *_ in best]}))
