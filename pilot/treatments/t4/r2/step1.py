import numpy as np
import pandas as pd

df = pd.read_csv("../../../data/fifa1000.csv")

# "Unusually good young": among players of similar age, OVR is far above the age-peer norm (z-score)
age = df["Age-"]
grp = df.groupby(age)["OVR+"]
z = (df["OVR+"] - grp.transform("mean")) / grp.transform("std").fillna(1).replace(0, 1)
young = age <= age.quantile(0.5)
res = df.assign(z=z)[young & (z > 2)].sort_values("z", ascending=False)

print(f"{len(res)} unusually good young players (age <= {age.quantile(0.5)}, OVR z-score > 2 vs same-age peers)")
print(res[["OVR+", "Age-", "z"]].head(20).to_string())
