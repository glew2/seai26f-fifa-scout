"""Step 7: the best trade-offs between how good (OVR+) and how young (Age-) a player is: the Pareto front."""
import json
import numpy as np
from sklearn.cluster import KMeans
from oracle import spent
from step1 import load, get_labels, fit_predict, BUDGET, SEED_N, BATCH

if __name__ == "__main__":
    header, X, goals = load()
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)

    # Labelling as in steps 1, 4 and 6: diverse k-means seeds, then UCB rounds aimed at good young players.
    known = {}
    km = KMeans(n_clusters=SEED_N, n_init=10, random_state=0).fit(Xs)
    get_labels({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_}, known)
    while spent() < BUDGET:
        mu, sd, _ = fit_predict(Xs, known)
        ucb = mu + sd
        ucb[list(known)] = -np.inf
        get_labels(np.argsort(-ucb)[:BATCH], known)

    # Pareto front on true labels: keep a player unless someone else is at least as good AND at least
    # as young, and strictly better on one of the two.
    rows = sorted(known)
    ovr = np.array([known[r]["OVR+"] for r in rows])
    age = np.array([known[r]["Age-"] for r in rows])
    dominated = [((ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))).any()
                 for i in range(len(rows))]
    front = sorted((i for i in range(len(rows)) if not dominated[i]), key=lambda i: (age[i], -ovr[i]))

    print(f"Labels used: {spent()}; {len(front)} of {len(rows)} labelled players are on the best trade-off list")
    print("Best trade-offs, youngest first (no one else is both better and younger):")
    for i in front:
        print(f"  row {rows[i]:4d}  Age {age[i]:4.1f}  OVR {ovr[i]:5.1f}")
    print(json.dumps({"front": [int(rows[i]) for i in front]}))
