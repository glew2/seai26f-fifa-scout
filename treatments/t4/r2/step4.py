import numpy as np
from sklearn.preprocessing import StandardScaler

from step2 import df, X  # importing step2 also prints its output (df now has "type", X is the scaled skills)

cols = list(X.columns)
scaler = StandardScaler().fit(df[cols])           # same scaling step2 used
centroids = X.groupby(df["type"]).mean()          # KMeans centers = cluster means


def classify(players):
    """Return the type (cluster id) for new players' raw stats (DataFrame with the skill columns)."""
    Z = scaler.transform(players[cols])
    d = ((Z[:, None, :] - centroids.values[None]) ** 2).sum(-1)
    return centroids.index[d.argmin(1)]


# Demo: pretend the first 5 players are new; the answer should match their known type
demo = df.head(5)
for (i, row), t in zip(demo.iterrows(), classify(demo)):
    print(f"Player {i}: OVR {row['OVR+']:.0f}, age {row['Age-']:.0f} -> Type {t} "
          f"(top traits: {', '.join(centroids.loc[t].nlargest(5).index)}); step2 type = {row['type']}")
print("Agreement with step2 on all players:", (classify(df) == df["type"]).mean())
