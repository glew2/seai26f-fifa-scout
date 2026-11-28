import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict
from step1 import load

if __name__ == "__main__":
    cols, data = load()
    y = data[:, cols.index("OVR+")]
    keep = [i for i, c in enumerate(cols) if c != "OVR+"]  # stats + age; OVR+ is the target
    X = data[:, keep]
    model = RandomForestRegressor(200, random_state=0, n_jobs=-1)
    pred = cross_val_predict(model, X, y, cv=5)  # honest out-of-fold guesses
    err = np.abs(pred - y)
    assert len(pred) == len(y)
    print("Guessing OVR from stats (random forest, 5-fold out-of-fold predictions):")
    print(f"MAE={err.mean():.2f}  R^2={1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}")
    print(f"within 2 points: {(err <= 2).mean():.0%}")
    print("row  actual  guess")
    for i in range(5):
        print(f"{i:>3} {y[i]:>6.0f} {pred[i]:>6.1f}")
    model.fit(X, y)
    top = np.argsort(-model.feature_importances_)[:5]
    print("Most useful stats:", ", ".join(cols[keep[j]] for j in top))
