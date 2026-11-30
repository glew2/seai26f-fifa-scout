import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label

# step1.py is deliberately not imported: importing it runs its whole search, which
# spends all 50 labels on young stars, a poor sample for guessing any player.


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


rows = load("../../../data/scout1000.csv")
new = load("../../../data/guess_reports.csv")
cols = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(r[c]) for c in cols] for r in rows])
X_new = np.array([[float(r[c]) for c in cols] for r in new])

# Label 50 players spread across all player types: the one nearest each cluster centre.
scaler = StandardScaler().fit(X)
Z = scaler.transform(X)
distance = KMeans(n_clusters=50, n_init=10, random_state=1).fit_transform(Z)
chosen = []
for column in distance.T:
    chosen.append(next(int(i) for i in column.argsort() if int(i) not in chosen))
y = np.array([label(i)["OVR+"] for i in chosen])

# Keep whichever model has the smallest leave-one-out error on the bought labels.
models = {
    "ridge": RidgeCV(alphas=np.logspace(-2, 3, 30)),
    "extra trees": ExtraTreesRegressor(n_estimators=100, random_state=1),
    "gaussian process": GaussianProcessRegressor(
        kernel=DotProduct() + 10.0 * RBF(10.0) + WhiteKernel(1.0),
        normalize_y=True,
    ),
}
models = {name: make_pipeline(StandardScaler(), m) for name, m in models.items()}
errors = {
    name: np.abs(cross_val_predict(m, X[chosen], y, cv=LeaveOneOut()) - y).mean()
    for name, m in models.items()
}
best = min(errors, key=errors.get)
guesses = models[best].fit(X[chosen], y).predict(X_new)
guesses = [round(float(g), 1) for g in np.clip(guesses, 1, 99)]

print(f"Labelled {len(chosen)} players. Leave-one-out average error (OVR points):")
for name, error in errors.items():
    print(f"  {name:17s} {error:.2f}{'  <- used' if name == best else ''}")
print("First 10 new players (row: guessed OVR):")
for i, g in enumerate(guesses[:10]):
    print(f"  {i:3d}: {g}")
print(json.dumps({"guesses": guesses}))
