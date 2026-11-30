"""Step 2: guess OVR+ for new players from their free stats, using <= 50 labels."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from oracle import label, spent
from step1 import load, BUDGET

GUESS_PATH = "../../../data/guess_reports.csv"


def train_ovr_model(X, budget=BUDGET, seed=0):
    # Diverse sample: label the player nearest each of `budget` k-means centres.
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=budget, n_init=10, random_state=seed).fit(Xs)
    idx = sorted({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_})
    y = np.array([label(i)["OVR+"] for i in idx])
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    cv = cross_val_predict(model, X[idx], y, cv=5)
    mae = float(np.mean(np.abs(cv - y)))
    return model.fit(X[idx], y), mae


if __name__ == "__main__":
    X, _ = load()
    Xg, _ = load(GUESS_PATH)
    model, mae = train_ovr_model(X)
    guesses = model.predict(Xg)
    print(f"Labelled {spent()} players; 5-fold CV mean abs error on OVR: {mae:.2f}")
    print(f"{'row':>5} {'guess OVR':>10}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {g:>10.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))
