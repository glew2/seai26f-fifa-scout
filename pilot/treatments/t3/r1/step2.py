import csv
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

PATH = "../../../data/fifa1000.csv"
K_RANGE = range(3, 9)

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)

# Cluster on skill attributes only: drop the goals (OVR, Age) so types reflect play style, not level/age.
feat = [i for i, h in enumerate(header) if h not in ("OVR+", "Age-")]
names = [header[i] for i in feat]
Z = StandardScaler().fit_transform(X[:, feat])
Z = PCA(n_components=0.95, random_state=0).fit_transform(Z)  # drop noise/collinearity (GK block, sub-stats)

# Pick k by silhouette.
best = max(((silhouette_score(Z, KMeans(k, n_init=10, random_state=0).fit_predict(Z)), k) for k in K_RANGE))
k = best[1]
labels = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
print(f"{len(X)} players -> {k} types (silhouette {best[0]:.2f})")

# Name each type by its most distinctive attributes (highest z-score vs. population mean).
S = StandardScaler().fit_transform(X[:, feat])
ovr, age = X[:, header.index("OVR+")], X[:, header.index("Age-")]
for c in range(k):
    m = labels == c
    prof = S[m].mean(axis=0)
    top = np.argsort(-prof)[:5]
    print(f"\nType {c}: {m.sum()} players, avg OVR {ovr[m].mean():.1f}, avg age {age[m].mean():.1f}")
    print("  signature: " + ", ".join(f"{names[j]} ({prof[j]:+.1f})" for j in top))
    print("  weakest:   " + ", ".join(f"{names[j]} ({prof[j]:+.1f})" for j in np.argsort(prof)[:3]))
    best_i = np.where(m)[0][np.argsort(-ovr[m])[:3]]
    print("  top rows:  " + ", ".join(f"{i} (OVR {ovr[i]:.0f}, age {age[i]:.0f})" for i in best_i))
