import csv
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
cols = rows[0]
X = np.array(rows[1:], dtype=float)
ovr = X[:, cols.index("OVR+")]

# Cluster on skills only: drop OVR (quality) and Age so types mean "style", not "level".
feat = [c for c in cols if c not in ("OVR+", "Age-")]
Z = StandardScaler().fit_transform(X[:, [cols.index(c) for c in feat]])

# Pick k by silhouette (ponytail: k range 4-8 is a guess; widen if scout wants finer types)
best = max(
    (KMeans(k, n_init=10, random_state=0).fit(Z) for k in range(4, 9)),
    key=lambda m: silhouette_score(Z, m.labels_),
)
labels, k = best.labels_, best.n_clusters

# Name each cluster from its centroid on the six headline stats (+ GK).
NAMES = {"SHO": "Finisher", "PAS": "Playmaker", "DEF": "Destroyer",
         "PAC": "Pacey winger", "DRI": "Dribbler", "PHY": "Physical powerhouse"}
fi = {c: i for i, c in enumerate(feat)}
names, seen = [], {}
for c in range(k):
    cen = best.cluster_centers_[c]
    if cen[fi["GK Diving"]] > 1:
        n = "Goalkeeper"
    else:
        n = NAMES[max(NAMES, key=lambda s: cen[fi[s]])]
    seen[n] = seen.get(n, 0) + 1
    names.append(n if seen[n] == 1 else f"{n} ({seen[n]})")

print(f"{len(X)} players grouped into {k} types (silhouette-chosen)\n")
for c in np.argsort(-np.bincount(labels)):
    m = labels == c
    top = np.argsort(-best.cluster_centers_[c])[:4]
    print(f"{names[c]:<24} n={m.sum():<4} avg OVR={ovr[m].mean():.1f}  "
          f"signature: {', '.join(feat[i] for i in top)}")
    print(f"{'':<24} example rows: {np.where(m)[0][:5].tolist()}")

assert len(labels) == len(X) and len(set(names)) == k
