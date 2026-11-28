import numpy as np
from scipy.stats import spearmanr

from step2 import player_types

if __name__ == "__main__":
    df = player_types()
    print(df.groupby("Skill moves")["OVR+"].agg(["count", "mean"]).round(1).to_string())
    rho, p = spearmanr(df["Skill moves"], df["OVR+"])
    print(f"Spearman rho={rho:.3f}, p={p:.2g}")
    # confound check: partial out age with a quadratic trend, as in step1
    a = df["Age-"].to_numpy(float)
    res = lambda v: v - np.polyval(np.polyfit(a, v, 2), a)
    rho2, p2 = spearmanr(res(df["Skill moves"].to_numpy(float)), res(df["OVR+"].to_numpy(float)))
    print(f"Controlling for age: rho={rho2:.3f}, p={p2:.2g}")
    assert rho > 0 and p < 0.05
