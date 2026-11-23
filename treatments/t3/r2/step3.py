import csv
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

y = X[:, header.index("OVR+")]
feat = [j for j, h in enumerate(header) if h != "OVR+"]  # all stats incl. age; OVR is the target
names = [header[j] for j in feat]
F = X[:, feat]

models = {
    "Ridge (linear)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "GradientBoosting": GradientBoostingRegressor(random_state=0),
}

# Honest accuracy: 5-fold out-of-fold predictions (each player predicted by a model that never saw him).
cv = KFold(5, shuffle=True, random_state=0)
oof = {}
print(f"{len(y)} players, {len(feat)} stats -> predict OVR (baseline MAE guessing the mean: "
      f"{mean_absolute_error(y, np.full_like(y, y.mean())):.2f})")
for name, m in models.items():
    oof[name] = cross_val_predict(m, F, y, cv=cv)
    print(f"{name:18s} CV MAE {mean_absolute_error(y, oof[name]):.2f} | R2 {r2_score(y, oof[name]):.3f}")

best = min(oof, key=lambda k: mean_absolute_error(y, oof[k]))
print(f"\nBest: {best}")

# What drives the rating (fit on all data).
gb = models["GradientBoosting"].fit(F, y)
print("\nTop 8 stats driving OVR (GB importance):")
for j in np.argsort(-gb.feature_importances_)[:8]:
    print(f"  {names[j]:16s} {gb.feature_importances_[j]:.3f}")

# Sample guesses: first 8 players, out-of-fold prediction vs. actual.
print(f"\n{'row':>4} {'actual':>7} {'guess':>7} {'err':>6}")
for i in range(8):
    print(f"{i:>4} {y[i]:>7.0f} {oof[best][i]:>7.1f} {oof[best][i]-y[i]:>6.1f}")

# self-check: model must beat the mean-guess baseline
assert mean_absolute_error(y, oof[best]) < mean_absolute_error(y, np.full_like(y, y.mean()))
# ponytail: default GBM, no tuning; add a grid search if the scout needs tighter guesses.
