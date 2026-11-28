"""Step 2: guess OVR+ for new players from their free stats, using at most 50 oracle labels."""
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, get, load

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def diverse_labels(X, Xnew, budget=BUDGET, seed=0):
    """Label the pool player closest to each k-means centre of pool+new players."""
    scaler = StandardScaler().fit(np.vstack([X, Xnew]))
    Xs = scaler.transform(X)
    km = KMeans(n_clusters=budget, n_init=10, random_state=seed).fit(scaler.transform(np.vstack([X, Xnew])))
    labels = {}
    for c in km.cluster_centers_:
        for i in np.argsort(((Xs - c) ** 2).sum(1)):
            if int(i) not in labels:
                get(labels, int(i))
                break
    return labels


def make_models():
    return [RidgeCV(alphas=np.logspace(-2, 3, 30)),
            RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0)]


def fit_predict(Xtr, y, Xte):
    scaler = StandardScaler().fit(Xtr)
    A, B = scaler.transform(Xtr), scaler.transform(Xte)
    return np.mean([m.fit(A, y).predict(B) for m in make_models()], axis=0)


def main():
    _, _, X = load()
    _, _, Xnew = load(GUESS)
    labels = diverse_labels(X, Xnew)
    idx = np.array(sorted(labels))
    y = np.array([labels[i]["OVR+"] for i in idx])

    # Leave-one-out check of the ensemble on the labelled players.
    loo = []
    for k in range(len(idx)):
        mask = np.arange(len(idx)) != k
        loo.append(fit_predict(X[idx[mask]], y[mask], X[idx[k:k + 1]])[0])
    mae = np.mean(np.abs(np.array(loo) - y))

    guesses = fit_predict(X[idx], y, Xnew)
    print(f"Labelled {spent()} players (budget {BUDGET}). Leave-one-out MAE on OVR+: {mae:.2f}")
    print(f"{'row':>5} {'guess OVR':>10}")
    for r, g in enumerate(guesses[:10]):
        print(f"{r:>5} {g:>10.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))


if __name__ == "__main__":
    main()
