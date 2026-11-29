"""Step 2: guess OVR+ for new players from their free stats, using at most 50 labels."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from oracle import spent
from step1 import load, get_labels, BUDGET

GUESS_PATH = "../../../data/guess_reports.csv"

if __name__ == "__main__":
    header, X, goals = load()
    _, G, _ = load(GUESS_PATH)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs, Gs = (X - mu) / sd, (G - mu) / sd

    # Label a diverse, representative sample: the pool player nearest each of BUDGET k-means centres.
    km = KMeans(n_clusters=BUDGET, n_init=10, random_state=0).fit(Xs)
    rows = sorted({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_})
    known = get_labels(rows, {})
    rows = sorted(known)
    y = np.array([known[r]["OVR+"] for r in rows])

    model = RidgeCV(alphas=np.logspace(-3, 3, 25))
    mae = -cross_val_score(model, Xs[rows], y, cv=5, scoring="neg_mean_absolute_error").mean()
    model.fit(Xs[rows], y)
    guesses = [round(float(v), 2) for v in model.predict(Gs)]

    print(f"Labels used: {spent()}; ridge alpha {model.alpha_:.3g}; 5-fold CV MAE {mae:.2f}")
    print("First 10 guesses for guess_reports.csv:")
    for i, g in enumerate(guesses[:10]):
        print(f"  row {i:3d}  OVR guess {g:5.1f}")
    print(json.dumps({"guesses": guesses}))
