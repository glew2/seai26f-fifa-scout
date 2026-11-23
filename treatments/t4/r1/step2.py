import numpy as np
from sklearn.cluster import KMeans
from step1 import load

K = 6


def player_types(data, cols, k=K):
    """Cluster players on standardized attributes (not OVR/Age). Returns (labels, names per cluster)."""
    keep = [i for i, c in enumerate(cols) if c not in ("OVR+", "Age-")]
    X = data[:, keep]
    Z = (X - X.mean(0)) / X.std(0)
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    names = []
    for c in range(k):
        m = Z[labels == c].mean(0)
        names.append(", ".join(cols[keep[j]] for j in np.argsort(-m)[:4]))
    return labels, names


if __name__ == "__main__":
    cols, data = load()
    labels, names = player_types(data, cols)
    o, a = cols.index("OVR+"), cols.index("Age-")
    assert len(labels) == len(data)
    print("Player types (clusters), described by their standout attributes:")
    for c, n in enumerate(names):
        m = labels == c
        print(f"type {c}: n={m.sum():>3}  avg OVR={data[m, o].mean():.1f}  avg age={data[m, a].mean():.1f}  strongest: {n}")
