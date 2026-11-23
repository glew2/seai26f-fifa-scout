from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd

from step1 import df  # reuse loaded data (importing step1 also prints its output)

# Cluster on skills only (drop overall rating and age), so types reflect playing style
X = pd.DataFrame(StandardScaler().fit_transform(df.drop(columns=["OVR+", "Age-"])),
                 columns=df.columns.drop(["OVR+", "Age-"]))
df["type"] = KMeans(n_clusters=6, n_init=10, random_state=0).fit_predict(X)

# Describe each type by its most distinctive attributes (highest mean z-score)
for t, z in X.groupby(df["type"]).mean().iterrows():
    g = df[df["type"] == t]
    print(f"Type {t}: {len(g)} players, mean OVR {g['OVR+'].mean():.1f}, mean age {g['Age-'].mean():.1f}, "
          f"top traits: {', '.join(z.nlargest(5).index)}")
