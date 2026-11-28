import numpy as np

from step1 import df, res  # importing step1 also prints its output; res = top young prospects

# OVR was used to pick the prospects, so testing OVR would be circular.
# Test on independent evidence instead: the six headline stats (PAC..PHY), which are not part of the selection.
stats = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
score = df[stats].mean(axis=1)
pool = score[df["Age-"] <= df["Age-"].quantile(0.5)]  # all young players, same pool step1 selected from

obs = score[res.index].mean()
rng = np.random.default_rng(0)
null = np.array([rng.choice(pool.values, len(res), replace=False).mean() for _ in range(10000)])
p = (null >= obs).mean()

print(f"\nProspects' mean headline-stat score: {obs:.1f} vs other young players: {pool.drop(res.index).mean():.1f}")
print(f"Random groups of {len(res)} young players: mean {null.mean():.1f}, 95th pct {np.percentile(null, 95):.1f}")
print(f"Permutation p-value = {p:.4f} -> " + ("really better, not luck" if p < 0.05 else "could be luck"))
