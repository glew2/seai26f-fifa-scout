"""Step 9: spot scouting reports whose stats look like data entry errors (no labels needed)."""
import json
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from oracle import spent
from step1 import load

SUSPECT_PATH = "../../../data/suspect_reports.csv"
ALPHAS = np.logspace(-2, 3, 30)

if __name__ == "__main__":
    _, names, X = load()
    _, _, S = load(SUSPECT_PATH)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, ZS = (X - mu) / sd, (S - mu) / sd
    print(f"Loaded {len(X)} pool players and {len(S)} suspect reports; labels bought: {spent()}")

    # Stats hang together (e.g. PAC ~ Acceleration + Sprint Speed). Predict each stat from all the
    # others on the clean pool; a typo shows up as a stat far from what its neighbours imply.
    R, RS = np.zeros_like(Z), np.zeros_like(ZS)
    for j in range(Z.shape[1]):
        others = [k for k in range(Z.shape[1]) if k != j]
        m = RidgeCV(alphas=ALPHAS)
        R[:, j] = Z[:, j] - cross_val_predict(m, Z[:, others], Z[:, j], cv=5)
        RS[:, j] = ZS[:, j] - m.fit(Z[:, others], Z[:, j]).predict(ZS[:, others])
    rsd = R.std(0) + 1e-9
    zr, zrs = np.abs(R / rsd), np.abs(RS / rsd)

    # Also: values outside anything seen in the pool (in pool SDs beyond min/max).
    lo, hi = X.min(0), X.max(0)
    out = np.maximum(lo - S, S - hi).clip(0) / sd
    score = np.maximum(zrs, 3 + 3 * out * (out > 0)).max(1)
    culprit = np.maximum(zrs, 3 + 3 * out * (out > 0)).argmax(1)

    thr = np.quantile(zr.max(1), 0.99)  # what even the pool's oddest 1% look like
    print(f"Suspicion = worst standardized surprise in any one stat; flag if > {thr:.1f} "
          f"(pool's 99th percentile)")
    order = [int(i) for i in np.argsort(-score) if score[i] > thr][:10]
    print("Most suspicious reports:")
    for i in order:
        j = culprit[i]
        print(f"  report {i:3d}  score {score[i]:6.1f}  {names[j]:20s} = {S[i, j]:g} "
              f"(pool range {lo[j]:g}-{hi[j]:g})")
    if not order:
        print("  none stand out")
    print(json.dumps({"suspects": order}))
