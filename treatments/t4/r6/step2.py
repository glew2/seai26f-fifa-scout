"""Step 2: guess a player's overall rating (OVR+) from his free stats."""
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent
from step1 import BUDGET, DATA, load

NEW = "../../../data/guess_reports.csv"


def main():
    _, X = load(DATA)
    _, X_new = load(NEW)
    scaler = StandardScaler().fit(X)
    Z, Z_new = scaler.transform(X), scaler.transform(X_new)

    # Label a diverse, representative sample: the player nearest each cluster centre.
    dist = KMeans(n_clusters=BUDGET, n_init=4, random_state=1).fit(Z).transform(Z)
    ids = list(dict.fromkeys(int(i) for i in dist.argmin(0)))
    y = np.array([label(i)["OVR+"] for i in ids])

    models = {
        "ridge": RidgeCV(alphas=np.logspace(-2, 3, 30)),
        "gaussian process": make_pipeline(GaussianProcessRegressor(
            kernel=DotProduct() + 1.0 * RBF(10.0) + WhiteKernel(), normalize_y=True)),
        "extra trees": ExtraTreesRegressor(n_estimators=200, random_state=1),
    }
    folds = KFold(10, shuffle=True, random_state=1)
    errors = {}
    for name, model in models.items():
        guess = cross_val_predict(model, Z[ids], y, cv=folds)
        errors[name] = float(np.abs(guess - y).mean())
        print(f"{name:17} cross-validated mean absolute error: {errors[name]:.2f} OVR points")

    chosen = min(errors, key=errors.get)
    guesses = models[chosen].fit(Z[ids], y).predict(Z_new)
    guesses = [round(float(g), 1) for g in np.clip(guesses, 1, 99)]

    print(f"Labelled {spent()} players. Using {chosen} to guess {len(guesses)} new players.")
    print(f"Typical error (estimated on the labelled sample): about {errors[chosen]:.1f} points.")
    print("First 10 guesses:", guesses[:10])
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
