"""Step 2: guess OVR+ for new players from their stats, using at most 50 oracle labels."""
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, SEED, Labeller, load

GUESS_PATH = "../../../data/guess_reports.csv"


class Blend:
    """Average of a linear model and a tree ensemble."""

    def __init__(self):
        self.ms = [RidgeCV(alphas=np.logspace(-2, 3, 20)),
                   ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1)]

    def fit(self, X, y):
        for m in self.ms:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], axis=0)

    def get_params(self, deep=False):
        return {}

    def set_params(self, **p):
        return self


def guess_ovr(budget=BUDGET):
    X, _ = load()
    G, _ = load(GUESS_PATH)
    scaler = StandardScaler().fit(np.vstack([X, G]))
    Xs, Gs = scaler.transform(X), scaler.transform(G)
    lab = Labeller(budget)

    # Diverse training set covering both pools: label the pool player nearest each centre.
    km = KMeans(n_clusters=budget, n_init=10, random_state=SEED).fit(np.vstack([Xs, Gs]))
    for c in km.cluster_centers_:
        if len(lab.y) >= budget:
            break
        order = np.argsort(((Xs - c) ** 2).sum(1))
        lab.get(next(i for i in order if int(i) not in lab.y))

    ids = np.array(sorted(lab.y))
    y = np.array([lab.y[i][0] for i in ids])
    cv = cross_val_predict(Blend(), Xs[ids], y, cv=5)
    mae = float(np.abs(cv - y).mean())
    model = Blend().fit(Xs[ids], y)
    return model.predict(Gs), mae, lab


if __name__ == "__main__":
    guesses, mae, lab = guess_ovr()
    print(f"Labelled {spent()} players for training.")
    print(f"Cross-validated mean absolute error on labelled players: {mae:.2f} OVR points")
    print("First 10 guesses (row, guessed OVR+):")
    for r, g in enumerate(guesses[:10]):
        print(f"  row {r:3d}  OVR {g:5.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))
