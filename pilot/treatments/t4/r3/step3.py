import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict

from step2 import PATH, player_types

if __name__ == "__main__":
    df = player_types()  # reuse step2 loader (adds a "type" column; drop it, keep raw stats)
    y = df["OVR+"]
    X = df.drop(columns=["OVR+", "type"])  # Age- stays as a stat
    pred = cross_val_predict(RandomForestRegressor(200, random_state=0, n_jobs=-1), X, y, cv=5)
    mae, r2 = np.abs(pred - y).mean(), 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"5-fold CV: MAE={mae:.2f} OVR points, R2={r2:.3f}")
    print(df.assign(predicted=pred.round(1))[["OVR+", "predicted", "Age-"]].head(10).to_string())
    assert r2 > 0.8
