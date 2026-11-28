import csv
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

ovr = X[:, header.index("OVR+")]
age = X[:, header.index("Age-")]
# Cluster on playing attributes only: drop the goals (OVR, Age) so types aren't just "good/young".
feat = [j for j, h in enumerate(header) if h not in ("OVR+", "Age-")]
names = [header[j] for j in feat]
Z = StandardScaler().fit_transform(X[:, feat])

# Pick k by silhouette (k=4..9; fixed seed so results are reproducible).
best = max(
    (
        (silhouette_score(Z, km.labels_), k, km)
        for k in range(4, 10)
        for km in [KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)]
    ),
    key=lambda t: t[0],
)
sil, k, km = best
labels = km.labels_

print(f"{len(Z)} players -> {k} player types (silhouette {sil:.2f})")
print("Types are described by the attributes where each group sits furthest above the pool average.\n")

for c in np.argsort(-np.bincount(labels)):
    m = labels == c
    cen = km.cluster_centers_[c]
    top = np.argsort(-cen)[:5]
    idx = np.where(m)[0]
    best_idx = idx[np.argsort(-ovr[idx])[:3]]
    print(f"Type {c}: {m.sum()} players | avg OVR {ovr[m].mean():.1f} | avg age {age[m].mean():.1f}")
    print("  signature: " + ", ".join(f"{names[j]} ({cen[j]:+.1f}sd)" for j in top))
    print("  top rows (row:OVR/age): " + ", ".join(f"{i}:{ovr[i]:.0f}/{age[i]:.0f}" for i in best_idx))

# self-check: every player assigned exactly once, no empty types
assert len(labels) == len(X) and set(labels) == set(range(k))
# ponytail: KMeans on z-scored attributes; swap for a GMM if scouts want soft/overlapping types.
