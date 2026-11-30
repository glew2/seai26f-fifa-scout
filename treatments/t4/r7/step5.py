"""Step 5: why are the low-rated players low-rated?"""
import contextlib
import csv
import io
import json

import numpy as np

# Importing step3 buys 50 labels, picked at random within each skill-move level
# (goalkeepers mostly left out). That suits this ask, so reuse it and hide its report.
with contextlib.redirect_stdout(io.StringIO()):
    import step3

with open(step3.DATA, newline="") as f:
    rows = list(csv.DictReader(f))
features = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(rows[i][c]) for c in features] for i in step3.ids])

low = step3.ovr <= np.quantile(step3.ovr, 1 / 3)
# Shortfall of the low-rated group, in standard deviations so columns are comparable.
gap = (X[~low].mean(0) - X[low].mean(0)) / np.maximum(X.std(0), 1e-9)
order = np.argsort(gap)[::-1]

# How often does each column stay in the top 3 when the sample is redrawn?
rng = np.random.default_rng(1)
top = np.zeros(len(features))
for _ in range(2000):
    s = rng.integers(0, len(low), len(low))
    x, l = X[s], low[s]
    g = (x[~l].mean(0) - x[l].mean(0)) / np.maximum(x.std(0), 1e-9)
    top[np.argsort(g)[-3:]] += 1
top /= 2000

print(f"Labelled {step3.spent()} players (goalkeepers mostly left out).")
print(f"'Low-rated' means OVR <= {step3.ovr[low].max():.0f}: {low.sum()} players, "
      f"compared with the other {(~low).sum()}.")
print(f"{'column':<20} {'low-rated':>9} {'others':>7} {'gap (sd)':>9} {'top 3 on redraw':>16}")
for j in order[:8]:
    print(f"{features[j]:<20} {X[low, j].mean():>9.1f} {X[~low, j].mean():>7.1f} "
          f"{gap[j]:>9.2f} {top[j]:>16.0%}")

worst = [features[j] for j in order[:3]]
print(f"Low-rated players fall furthest behind in: {', '.join(worst)}.")
print("These are the biggest differences seen, not proof that they cause the low rating. "
      "Close columns could swap places with another sample.")
print(json.dumps({"stats": worst}))
