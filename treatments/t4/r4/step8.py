"""Step 8: which one stat should each youngster work on to raise his OVR+ the most? (at most 50 labels)"""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from oracle import spent
from step1 import load, get_labels, BUDGET

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5.0  # a realistic training gain: +5 points on a 0-99 stat (capped at 99)

if __name__ == "__main__":
    header, X, goals = load()
    feats = [h for h in header if not h.endswith(("+", "-"))]
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)

    # Label the youngsters themselves, then a representative sample (as in steps 2 and 5) with the rest.
    known = get_labels(YOUNGSTERS, {})
    km = KMeans(n_clusters=BUDGET - len(known), n_init=10, random_state=0).fit(Xs)
    get_labels(sorted({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_}), known)
    rows = sorted(known)
    y = np.array([known[r]["OVR+"] for r in rows])

    # Trainable stats only: 0-99 attributes (star ratings like Weak foot / Skill moves are on another scale).
    trainable = [j for j, f in enumerate(feats) if f not in ("Weak foot", "Skill moves")]

    # Local linear model per youngster: ridge on raw stats, labelled players weighted by similarity
    # to him, so the advice reflects what matters for players like him (e.g. GK stats for keepers).
    advice = {}
    print(f"Labels used: {spent()}")
    for r in YOUNGSTERS:
        d2 = ((Xs[rows] - Xs[r]) ** 2).sum(1)
        w = np.exp(-d2 / (2 * np.median(d2[d2 > 0])))
        model = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(X[rows], y, sample_weight=w)
        x = X[r]
        gain = np.array([model.coef_[j] * min(STEP, max(0.0, 99 - x[j])) for j in trainable])
        k = int(np.argmax(gain))
        j = trainable[k]
        advice[str(r)] = feats[j]
        top3 = np.argsort(-gain)[:3]
        alts = ", ".join(f"{feats[trainable[i]]} {gain[i]:+.2f}" for i in top3)
        print(f"  row {r:4d}  OVR {known[r]['OVR+']:5.1f}  Age {known[r]['Age-']:4.1f}  "
              f"-> work on {feats[j]} ({x[j]:.0f} now); +{STEP:.0f} pts gains: {alts}")
    print(json.dumps({"advice": advice}))
