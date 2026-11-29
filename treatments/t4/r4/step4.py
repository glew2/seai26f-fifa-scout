"""Step 4: as stream reports arrive one at a time, flag players worth a closer look (good and young)."""
import json
import numpy as np
from sklearn.cluster import KMeans
from oracle import spent
from step1 import load, get_labels, fit_predict, BUDGET, SEED_N, BATCH

STREAM_PATH = "../../../data/stream_reports.csv"
TOP_FRAC = 0.10  # flag reports scoring like the top 10% of the scouting pool

if __name__ == "__main__":
    header, X, goals = load()
    _, S, _ = load(STREAM_PATH)
    mu_x, sd_x = X.mean(0), X.std(0) + 1e-9
    Xs, Ss = (X - mu_x) / sd_x, (S - mu_x) / sd_x

    # Labelling as in step 1: diverse k-means seeds, then UCB rounds aimed at good young players.
    known = {}
    km = KMeans(n_clusters=SEED_N, n_init=10, random_state=0).fit(Xs)
    get_labels({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_}, known)
    while spent() < BUDGET:
        mu, sd, _ = fit_predict(Xs, known)
        ucb = mu + sd
        ucb[list(known)] = -np.inf
        get_labels(np.argsort(-ucb)[:BATCH], known)

    # Final model, fixed before the stream starts. Each row's prediction depends only on that row,
    # so stacking the stream here just batches the per-report predictions.
    n = len(Xs)
    mu, sd, _ = fit_predict(np.vstack([Xs, Ss]), known)
    pool_mu, stream_mu = mu[:n], mu[n:]
    threshold = np.quantile(pool_mu, 1 - TOP_FRAC)  # set from scout1000.csv only
    print(f"Labels used: {spent()}; flag threshold (pool top {TOP_FRAC:.0%}) = {threshold:+.2f}")

    flagged = []
    for i in range(len(Ss)):  # reports arrive one at a time; decide immediately
        if stream_mu[i] >= threshold:
            flagged.append(i)
            print(f"  report {i:3d}: predicted score {stream_mu[i]:+.2f} -> FLAG, worth a closer look")
    print(f"Flagged {len(flagged)} of {len(Ss)} reports.")
    print(json.dumps({"flagged": flagged}))
