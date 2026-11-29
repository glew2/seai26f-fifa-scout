"""Step 5: why are the low-rated players low-rated? Find the free stats most to blame (at most 50 labels)."""
import json
import numpy as np
from sklearn.cluster import KMeans
from oracle import spent
from step1 import load, get_labels, BUDGET

LOW_FRAC = 0.25  # "low-rated" = bottom quarter of the labelled sample by OVR+

if __name__ == "__main__":
    header, X, goals = load()
    feats = [h for h in header if not h.endswith(("+", "-"))]
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)

    # Representative sample (as in step 2): the pool player nearest each of BUDGET k-means centres.
    km = KMeans(n_clusters=BUDGET, n_init=10, random_state=0).fit(Xs)
    known = get_labels(sorted({int(np.argmin(((Xs - c) ** 2).sum(1))) for c in km.cluster_centers_}), {})
    rows = sorted(known)
    y = np.array([known[r]["OVR+"] for r in rows])
    Z = Xs[rows]

    # Blame = how far low-rated players fall short on a stat (in pool SDs), weighted by how strongly
    # that stat goes with OVR+. A stat is to blame if it both tracks rating and is weak in low-rated players.
    low = y <= np.quantile(y, LOW_FRAC)
    r = np.array([np.corrcoef(Z[:, j], y)[0, 1] if Z[:, j].std() > 0 else 0.0 for j in range(Z.shape[1])])
    gap = Z[low].mean(0) - Z.mean(0)
    blame = -r * gap
    order = np.argsort(-blame)

    print(f"Labels used: {spent()}; low-rated = OVR+ <= {np.quantile(y, LOW_FRAC):.1f} "
          f"({low.sum()} of {len(y)} labelled players, mean OVR {y[low].mean():.1f} vs {y.mean():.1f} overall)")
    print("Stats most to blame (corr with OVR+, low-rated shortfall in SDs, blame):")
    for j in order[:10]:
        print(f"  {feats[j]:20s} r={r[j]:+.2f}  gap={gap[j]:+.2f}  blame={blame[j]:+.3f}")
    top = [feats[j] for j in order[:3]]
    print(f"Answer: low-rated players are mainly held back by weak {', '.join(top)}.")
    print(json.dumps({"stats": top}))
