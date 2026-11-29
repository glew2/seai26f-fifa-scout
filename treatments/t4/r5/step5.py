"""Step 5: why are the low-rated players low-rated? Blame the stats that drag their predicted OVR+ down (at most 50 oracle labels)."""
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, SEED, Labeller, load

LOW_FRACTION = 0.25  # "low-rated" = bottom 25% of the pool by predicted OVR+


def blame_low_rated(budget=BUDGET, low_fraction=LOW_FRACTION):
    X, feats = load()
    Xs = StandardScaler().fit_transform(X)
    lab = Labeller(budget)

    # Diverse labelled sample (as in step 2): the player nearest each k-means centre.
    km = KMeans(n_clusters=budget, n_init=10, random_state=SEED).fit(Xs)
    for c in km.cluster_centers_:
        order = np.argsort(((Xs - c) ** 2).sum(1))
        lab.get(next(i for i in order if int(i) not in lab.y))

    ids = np.array(sorted(lab.y))
    y = np.array([lab.y[i][0] for i in ids])

    # Linear model on standardized stats: each stat's contribution is coef * value.
    model = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xs[ids], y)
    pred = model.predict(Xs)
    low = pred <= np.quantile(pred, low_fraction)

    # How much each stat lowers the low group's rating relative to the average player.
    contrib = model.coef_ * (Xs[low].mean(0) - Xs.mean(0))
    order = np.argsort(contrib)  # most negative first = most to blame
    table = [(feats[j], float(contrib[j]), float(X[low, j].mean()), float(X[:, j].mean())) for j in order]
    gap = float(pred[low].mean() - pred.mean())
    return table, gap, int(low.sum())


if __name__ == "__main__":
    table, gap, n_low = blame_low_rated()
    print(f"Labelled {spent()} players to learn how stats drive OVR+.")
    print(f"Low-rated group: {n_low} players, predicted OVR+ {gap:+.1f} vs pool average.")
    print("Stats dragging them down most (stat | OVR points lost | low-group mean | pool mean):")
    for name, c, lm, am in table[:10]:
        print(f"  {name:20s} | {c:+6.2f} | {lm:6.1f} | {am:6.1f}")
    print(json.dumps({"stats": [t[0] for t in table[:3]]}))
