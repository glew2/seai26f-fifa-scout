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

# Same recipe as step2: cluster on playing attributes only (no OVR / Age), z-scored, k by silhouette.
feat = [j for j, h in enumerate(header) if h not in ("OVR+", "Age-")]
names = [header[j] for j in feat]


def fit_types(rows):
    sc = StandardScaler().fit(rows[:, feat])
    Z = sc.transform(rows[:, feat])
    sil, km = max(
        ((silhouette_score(Z, km.labels_), km)
         for k in range(4, 10)
         for km in [KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)]),
        key=lambda t: t[0],
    )
    return sc, km, sil


def describe(km, rows, c):
    """Signature = attributes where the type sits furthest above the pool average."""
    m = km.labels_ == c
    top = np.argsort(-km.cluster_centers_[c])[:5]
    sig = ", ".join(f"{names[j]} ({km.cluster_centers_[c][j]:+.1f}sd)" for j in top)
    return (f"{m.sum()} players, avg OVR {rows[m, header.index('OVR+')].mean():.1f}, "
            f"avg age {rows[m, header.index('Age-')].mean():.1f} | {sig}")


def classify(sc, km, stats):
    """stats: dict {column name: value} (needs all attribute columns; OVR/Age ignored).
    Returns (type id, confidence 0-1, runner-up type id)."""
    v = np.array([[float(stats[h]) for h in names]])
    d = km.transform(sc.transform(v))[0]
    order = np.argsort(d)
    # confidence: how much closer the best type is than the runner-up (0 = borderline, 1 = clear-cut)
    conf = 1 - d[order[0]] / d[order[1]]
    return int(order[0]), float(conf), int(order[1])


# Demo: fit on all but the last 8 players, then treat those 8 as "new" players.
train, new = X[:-8], X[-8:]
sc, km, sil = fit_types(train)
print(f"Fitted {len(train)} players -> {km.n_clusters} player types (silhouette {sil:.2f})\n")
for c in np.argsort(-np.bincount(km.labels_)):
    print(f"Type {c}: {describe(km, train, c)}")

print("\nNew players:")
for i, row in enumerate(new):
    stats = dict(zip(header, row))
    t, conf, alt = classify(sc, km, stats)
    print(f"  new #{i}: OVR {stats['OVR+']:.0f}, age {stats['Age-']:.0f} -> Type {t} "
          f"(confidence {conf:.2f}, runner-up Type {alt})")
    print(f"     {describe(km, train, t)}")

# self-check: classifying known players reproduces their cluster labels
chk = [classify(sc, km, dict(zip(header, train[i])))[0] for i in range(50)]
assert chk == list(km.labels_[:50])
# ponytail: nearest-centroid on KMeans; use a GMM for soft probabilities if scouts want "70% type A / 30% type B".
