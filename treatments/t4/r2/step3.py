from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

from step1 import df  # importing step1 also prints its output

X, y = df.drop(columns=["OVR+"]), df["OVR+"]
model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)

r2 = cross_val_score(model, X, y, cv=5, scoring="r2")
mae = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
print(f"Predicting OVR from stats (5-fold CV): R2 = {r2.mean():.3f}, MAE = {mae.mean():.2f} rating points")

model.fit(X, y)
print("Top drivers of OVR:")
print(pd_imp := __import__("pandas").Series(model.feature_importances_, X.columns).nlargest(8).round(3).to_string())

# Demo: guess a few players' ratings
demo = df.head(5)
print(demo[["OVR+"]].assign(predicted=model.predict(demo.drop(columns=["OVR+"])).round(1)).to_string())
