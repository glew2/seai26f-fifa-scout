import numpy as np
import pandas as pd


def unusual_young(path="../../../data/fifa1000.csv", top=10):
    """Rank players by how far their OVR exceeds what their age predicts (z-score of the residual)."""
    df = pd.read_csv(path)
    a, o = df["Age-"].to_numpy(float), df["OVR+"].to_numpy(float)
    resid = o - np.polyval(np.polyfit(a, o, 2), a)  # ponytail: quadratic age trend, swap for a better model if needed
    df["score"] = resid / resid.std()
    young = df["Age-"] <= df["Age-"].quantile(0.5)  # "young" = younger than the median age
    return df[young].sort_values("score", ascending=False).head(top)


if __name__ == "__main__":
    res = unusual_young()
    assert res["score"].is_monotonic_decreasing
    print(res[["OVR+", "Age-", "PAC", "SHO", "PAS", "DRI", "score"]].to_string())
