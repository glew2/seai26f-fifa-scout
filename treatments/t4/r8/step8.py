import contextlib
import io
import json

import numpy as np
from sklearn.linear_model import Ridge

# Importing step5 (and through it step2) buys 50 players spread across all player types,
# a good sample for learning what drives rating. Their printouts are hidden.
with contextlib.redirect_stdout(io.StringIO()):
    import step5

cols, X, outfield = step5.cols, step5.X, step5.outfield
ids, ovr = np.array(step5.step2.chosen), step5.step2.y

# Only single trainable stats: not the six summary columns or the 1-5 star ratings.
skip = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Weak foot", "Skill moves"}
trainable = [j for j, c in enumerate(cols) if c not in skip]

advice = {}
print("Estimated OVR gain from adding 10 points (up to 99) to one stat:")
print(" row  type        work on               now  est. OVR gain  runner-up")
for i in [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]:
    # Keepers are compared with keepers on GK stats, outfield players with outfield.
    use = [j for j in trainable
           if cols[j].startswith("GK ") != outfield[i]
           or (not outfield[i] and cols[j] == "Reactions")]
    same = outfield[ids] == outfield[i]
    peers = ids[same]

    # Players with a similar shape of stats (similar position) count for more.
    shape = X[:, use] - X[:, use].mean(1, keepdims=True)
    distance = np.linalg.norm(shape[peers] - shape[i], axis=1)
    width = max(np.sort(distance)[min(11, len(distance) - 1)], 1)
    weight = np.exp(-((distance / width) ** 2))

    # Weights are kept non-negative: improving a stat should never lower a rating.
    model = Ridge(alpha=30, positive=True).fit(
        X[peers][:, use], ovr[same], sample_weight=weight)
    gain = model.coef_ * np.clip(99 - X[i, use], 0, 10)
    first, second = np.argsort(-gain)[:2]
    advice[str(i)] = cols[use[first]]
    print(f"{i:4d}  {'outfield' if outfield[i] else 'goalkeeper':10s}  "
          f"{cols[use[first]]:20s} {X[i, use[first]]:4.0f}  {gain[first]:+13.1f}  "
          f"{cols[use[second]]} ({gain[second]:+.1f})")

print("These are estimates from links across 50 other players, not measured training")
print("effects. Close runner-ups are about as good a choice, especially for keepers,")
print("where the sample is small.")
print(json.dumps({"advice": advice}))
