import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from step1 import unusual_young

PATH = "../../../data/fifa1000.csv"
SKILLS = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def player_types(path=PATH, k=5):
    """Cluster players on skill columns only (not OVR/Age) into k types, with a profile per type."""
    df = pd.read_csv(path)
    X = StandardScaler().fit_transform(df.drop(columns=["OVR+", "Age-"]))
    df["type"] = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    return df


if __name__ == "__main__":
    df = player_types()
    prof = df.groupby("type")[SKILLS + ["OVR+", "Age-"]].mean().round(1)
    prof.insert(0, "n", df["type"].value_counts().sort_index())
    print(prof.to_string())
    # reuse step1: tag each of the top unusual young players with their type
    top = unusual_young(PATH)
    print(top.join(df["type"])[["OVR+", "Age-", "score", "type"]].to_string())
    assert len(df) == prof["n"].sum()
