import contextlib
import io
import json

import numpy as np

# Importing step2 buys 50 players spread across all player types, a good sample for
# comparing weak and strong players. It spends the whole budget; its printout is hidden.
with contextlib.redirect_stdout(io.StringIO()):
    import step2

rows, cols, X = step2.rows, step2.cols, step2.X

# Goalkeepers are left out (same rule as step3): their outfield stats are low because
# of their position. Keepers have whole-number GK stats.
gk = [j for j, c in enumerate(cols) if c.startswith("GK ")]
outfield = ~np.all(X[:, gk] == np.round(X[:, gk]), axis=1)
stats = [j for j in range(len(cols)) if j not in gk]

keep = outfield[step2.chosen]
ids = np.array(step2.chosen)[keep]
ovr = step2.y[keep]
low = ovr <= np.quantile(ovr, 1 / 3)

# Blame = how far the low-rated group trails the rest, in typical spreads of that stat,
# so that stats on different scales can be compared.
sample = X[ids][:, stats]
low_mean = sample[low].mean(0)
rest_mean = sample[~low].mean(0)
spread = X[outfield][:, stats].std(0)
gap = (rest_mean - low_mean) / np.where(spread > 0, spread, 1)
order = np.argsort(-gap)

print(f"Compared {low.sum()} low-rated outfield players (average OVR {ovr[low].mean():.1f}) "
      f"with {(~low).sum()} others (average OVR {ovr[~low].mean():.1f}).")
print("Where the low-rated players trail the most:")
print(f"{'stat':20s} {'low-rated':>9s} {'others':>7s} {'gap (spreads)':>14s}")
for k in order[:8]:
    print(f"{cols[stats[k]]:20s} {low_mean[k]:9.1f} {rest_mean[k]:7.1f} {gap[k]:14.2f}")

top = [cols[stats[k]] for k in order[:3]]
print(f"Short answer: low-rated players fall furthest behind in {', '.join(top)}.")
print("These are links seen in a small sample, not proof that these stats cause a low rating.")
print(json.dumps({"stats": top}))
