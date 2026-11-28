import csv
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)

# Target is OVR; features are every other column (age included: it is a stat the scout knows).
t = header.index("OVR+")
feat = [i for i in range(len(header)) if i != t]
names = [header[i] for i in feat]
F, y = X[:, feat], X[:, t]

models = {
    "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "gbm": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0),
}

# 5-fold out-of-sample predictions, so the reported error is honest.
cv = KFold(5, shuffle=True, random_state=0)
preds = {}
print(f"{len(y)} players, OVR mean {y.mean():.1f} sd {y.std():.1f}")
print(f"{'model':>6} {'MAE':>5} {'RMSE':>5} {'R2':>6}")
for n, m in models.items():
    p = cross_val_predict(m, F, y, cv=cv)
    preds[n] = p
    e = p - y
    print(f"{n:>6} {np.abs(e).mean():>5.2f} {np.sqrt((e**2).mean()):>5.2f} {1 - (e**2).sum() / ((y - y.mean())**2).sum():>6.3f}")

# Blend of the two.
p = (preds["ridge"] + preds["gbm"]) / 2
e = p - y
print(f"{'blend':>6} {np.abs(e).mean():>5.2f} {np.sqrt((e**2).mean()):>5.2f} {1 - (e**2).sum() / ((y - y.mean())**2).sum():>6.3f}")
print(f"within 2 OVR points: {(np.abs(e) <= 2).mean():.0%}, within 5: {(np.abs(e) <= 5).mean():.0%}")

# What drives the rating: standardized ridge coefficients.
r = models["ridge"].fit(F, y)
coef = r[-1].coef_
print("\nTop drivers of OVR (standardized ridge coefficient):")
for j in np.argsort(-np.abs(coef))[:8]:
    print(f"  {names[j]:<16} {coef[j]:+.2f}")

# Demo: guess a few players' ratings (out-of-sample predictions).
print(f"\n{'row':>5} {'actual':>6} {'guess':>6}")
for i in range(5):
    print(f"{i:>5} {y[i]:>6.0f} {p[i]:>6.1f}")
