"""Step 2: guess OVR+ for new players from their free stats, using <= 50 labels."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from oracle import label, spent
from step1 import load, BUDGET, SEED

GUESS_PATH = "../../../data/guess_reports.csv"


def pick_diverse(Z, k, seed=SEED):
    """Rows nearest to k KMeans centres: a spread-out sample to label."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
    picks = []
    for c in km.cluster_centers_:
        for i in np.argsort(((Z - c) ** 2).sum(1)):
            if int(i) not in picks:
                picks.append(int(i))
                break
    return picks


def guess_ovr(X, Xnew, budget=BUDGET, seed=SEED):
    """Label a diverse sample, fit ridge + forest, average their OVR+ guesses."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, Znew = (X - mu) / sd, (Xnew - mu) / sd
    idx = pick_diverse(Z, budget, seed)
    y = np.array([label(i)["OVR+"] for i in idx])
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z[idx], y)
    rf = RandomForestRegressor(300, random_state=seed, min_samples_leaf=1).fit(Z[idx], y)
    fit = np.abs(ridge.predict(Z[idx]) - y).mean()
    return (ridge.predict(Znew) + rf.predict(Znew)) / 2, len(idx), fit


if __name__ == "__main__":
    _, names, X = load()
    _, _, Xnew = load(GUESS_PATH)
    print(f"Loaded {len(X)} labelable players and {len(Xnew)} new players.")
    guesses, n, fit = guess_ovr(X, Xnew)
    print(f"Labels bought: {spent()} (ridge train MAE {fit:.2f})")
    print("First 10 guesses (row, OVR+):")
    for r, g in enumerate(guesses[:10]):
        print(f"  row {r:3d}  OVR {g:5.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))
