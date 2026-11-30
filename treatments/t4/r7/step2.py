# step1.py has no functions to call, and importing it would spend the 50 labels
# on young standouts. Guessing ratings needs a sample that covers all kinds of players.
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


rows, new_rows = read(DATA), read(NEW)
features = [c for c in rows[0] if not c.endswith(("+", "-"))]
X, X_new = (np.array([[float(r[c]) for c in features] for r in data]) for data in (rows, new_rows))

# Label 50 different kinds of player: the one closest to the centre of each of 50 clusters.
Z = StandardScaler().fit_transform(X)
distances = KMeans(n_clusters=50, n_init=10, random_state=1).fit_transform(Z)
ids = []
for column in distances.T:
    ids.append(next(int(i) for i in np.argsort(column) if i not in ids))
y = np.array([label(i)["OVR+"] for i in ids])

kernel = (ConstantKernel() * DotProduct() + ConstantKernel() * RBF(10.0, (1.0, 1e3))
          + WhiteKernel(0.1, (1e-3, 1.0)))
model = VotingRegressor([
    ("gp", make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel, normalize_y=True))),
    ("trees", ExtraTreesRegressor(n_estimators=300, random_state=1)),
], weights=[2, 1])

check = cross_val_predict(model, X[ids], y, cv=KFold(10, shuffle=True, random_state=1))
guesses = [round(float(g), 1) for g in model.fit(X[ids], y).predict(X_new)]

print(f"Labelled {spent()} players to learn from.")
print(f"Cross-check on those players: typical miss {np.mean(np.abs(check - y)):.1f} rating points "
      f"(always guessing the average would miss by {np.mean(np.abs(y - y.mean())):.1f}).")
print("First 10 new players:")
for i, g in enumerate(guesses[:10]):
    print(f"  new player {i}: OVR about {g:.0f}")
print(json.dumps({"guesses": guesses}))
