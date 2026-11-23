import csv
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
cols = rows[0]
X = np.array(rows[1:], dtype=float)
y = X[:, cols.index("OVR+")]
feat = [c for c in cols if c != "OVR+"]
F = X[:, [cols.index(c) for c in feat]]

models = {
    "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "GradBoost": HistGradientBoostingRegressor(random_state=0),
}
cv = KFold(5, shuffle=True, random_state=0)
print(f"{len(X)} players, predicting OVR from {len(feat)} stats (5-fold CV)\n")
print(f"{'model':<10} {'MAE':>6} {'RMSE':>6} {'R2':>6}")
preds = {}
for name, m in models.items():
    p = cross_val_predict(m, F, y, cv=cv)
    preds[name] = p
    err = p - y
    r2 = 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"{name:<10} {np.abs(err).mean():>6.2f} {np.sqrt((err ** 2).mean()):>6.2f} {r2:>6.3f}")

# Show which stats matter most in the linear model, and a few sample guesses.
m = models["Ridge"].fit(F, y)
coef = m[-1].coef_
print("\nTop drivers of OVR (standardized ridge weights):")
for i in np.argsort(-np.abs(coef))[:8]:
    print(f"  {feat[i]:<16} {coef[i]:+.2f}")

best = min(preds, key=lambda n: np.abs(preds[n] - y).mean())
print(f"\nSample guesses ({best}, out-of-fold):")
print(f"{'row':>4} {'actual':>7} {'guess':>7}")
for i in range(8):
    print(f"{i:>4} {y[i]:>7.0f} {preds[best][i]:>7.1f}")

assert np.abs(preds[best] - y).mean() < y.std()  # beats guessing the mean
