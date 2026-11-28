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

# Same typing as step 2: skill attributes only (no OVR / Age), standardize, PCA, KMeans with k by silhouette.
feat = [i for i, h in enumerate(header) if h not in ("OVR+", "Age-")]
names = [header[i] for i in feat]


class PlayerTyper:
    def __init__(self, X):
        self.scaler = StandardScaler().fit(X)
        S = self.scaler.transform(X)
        self.pca = PCA(n_components=0.95, random_state=0).fit(S)
        Z = self.pca.transform(S)
        _, k = max((silhouette_score(Z, KMeans(k, n_init=10, random_state=0).fit_predict(Z)), k) for k in K_RANGE)
        self.km = KMeans(k, n_init=10, random_state=0).fit(Z)
        self.Z, self.S, self.labels = Z, S, self.km.labels_
        self.profiles = np.array([S[self.labels == c].mean(axis=0) for c in range(k)])

    def describe(self, c, n=4):
        return ", ".join(f"{names[j]} ({self.profiles[c][j]:+.1f})" for j in np.argsort(-self.profiles[c])[:n])

    def classify(self, stats):
        """stats: array of the skill attributes (same order as `names`). Returns type, confidence, similar player indices."""
        s = self.scaler.transform(np.asarray(stats, float).reshape(1, -1))
        z = self.pca.transform(s)
        d = np.linalg.norm(self.km.cluster_centers_ - z, axis=1)
        order = np.argsort(d)
        # confidence: how much closer the best type is than the runner-up (1 = clearly this type, 0 = on the border)
        conf = 1 - d[order[0]] / d[order[1]]
        near = np.argsort(np.linalg.norm(self.Z - z, axis=1))[:3]
        return order[0], conf, order[1], near


if __name__ == "__main__":
    # Demo: fit on 950 players, then type 6 unseen "new" players.
    train, test = X[:950][:, feat], X[950:956][:, feat]
    typer = PlayerTyper(train)
    print(f"{len(train)} players -> {typer.km.n_clusters} types")
    for c in range(typer.km.n_clusters):
        print(f"Type {c} ({(typer.labels == c).sum()} players): {typer.describe(c)}")
    print()
    for n, row in enumerate(test):
        c, conf, second, near = typer.classify(row)
        print(f"New player {n}: Type {c} (confidence {conf:.0%}, runner-up Type {second})")
        print(f"  signature: {typer.describe(c, 3)}")
        print(f"  similar existing rows: {', '.join(map(str, near))}")
