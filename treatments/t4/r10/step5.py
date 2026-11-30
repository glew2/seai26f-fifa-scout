"""Step 5: why are the low-rated players low-rated? Blame the stats that pull their OVR+ down most."""
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, Labeller, forest_predict, initial_rows, load

LOW_SHARE = 0.25  # "low-rated" = bottom quarter of the pool by OVR+


def main():
    _, free, X, _ = load()
    Xs = StandardScaler().fit_transform(X)

    # Spend the budget on a diverse sample (as in step 2) so the model covers the whole pool.
    lab = Labeller()
    rows = initial_rows(Xs, k=BUDGET)[: lab.left()]
    y = np.array([lab.get(i)["OVR+"] for i in rows])

    # Estimate OVR+ for every player, using real labels where we have them.
    ovr, _ = forest_predict(Xs, rows, y)
    ovr[rows] = y
    low = ovr <= np.quantile(ovr, LOW_SHARE)

    # Linear model: each stat's share of the gap = weight * how far low-rated players lag on it.
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xs[rows], y)
    gap = Xs[low].mean(0) - Xs.mean(0)
    blame = -ridge.coef_ * gap  # positive = drags low-rated players' OVR+ down
    order = np.argsort(-blame)

    print(f"Labelled {spent()} players; {low.sum()} players count as low-rated "
          f"(estimated OVR+ <= {ovr[low].max():.1f}), ridge alpha={ridge.alpha_:.3g}")
    print(f"Rating gap to average: {ovr[low].mean() - ovr.mean():.1f} OVR+ points")
    print(f"{'stat':>20} {'lag (sd)':>9} {'weight':>8} {'OVR+ lost':>10}")
    for j in order[:10]:
        print(f"{free[j]:>20} {gap[j]:>9.2f} {ridge.coef_[j]:>8.2f} {blame[j]:>10.2f}")
    print(json.dumps({"stats": [free[j] for j in order[:3]]}))


if __name__ == "__main__":
    main()
