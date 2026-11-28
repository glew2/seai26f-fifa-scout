from scipy.stats import spearmanr

from step1 import df  # importing step1 also prints its output

r, p = spearmanr(df["Skill moves"], df["OVR+"])
print(f"\nSpearman correlation, skill moves vs OVR: r = {r:.3f}, p = {p:.2g}")
print(df.groupby("Skill moves")["OVR+"].agg(["count", "mean"]).round(1).to_string())

# Confound check: skill moves may just track age/pace, so correlate after removing age effect
res = df[["Skill moves", "OVR+"]].apply(lambda c: c - df.groupby("Age-")[c.name].transform("mean"))
r2, p2 = spearmanr(res["Skill moves"], res["OVR+"])
print(f"Same, controlling for age (within-age-group): r = {r2:.3f}, p = {p2:.2g}")
print("Yes, higher skill moves go with higher ratings" if p < 0.05 and r > 0 else "No clear link")
