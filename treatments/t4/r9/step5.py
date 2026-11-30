"""Step 5: why are the low-rated players low-rated? Blame the stats that pull their predicted OVR+ down most."""
import json
import numpy as np
from oracle import spent
from step1 import load
from step2 import train_ovr_model

LOW_FRACTION = 0.25  # "low-rated" = bottom 25% of predicted OVR+ across the 1,000 players


def blame_stats(X, feats, low=LOW_FRACTION):
    # Reuse step 2: <= 50 diverse labels, ridge model of OVR+ from the free stats.
    model, mae = train_ovr_model(X)
    scaler, ridge = model[0], model[-1]
    pred = model.predict(X)
    lowmask = pred <= np.quantile(pred, low)
    # Per-stat contribution to each prediction, relative to an average labelled player.
    contrib = ((X - scaler.mean_) / scaler.scale_) * ridge.coef_
    blame = contrib[lowmask].mean(0)  # most negative = drags low-rated players down most
    order = np.argsort(blame)
    gap = X[lowmask].mean(0) - X[~lowmask].mean(0)
    return [(feats[j], float(blame[j]), float(gap[j])) for j in order], mae, int(lowmask.sum())


if __name__ == "__main__":
    X, feats = load()
    ranked, mae, n_low = blame_stats(X, feats)
    print(f"Labelled {spent()} players; OVR model CV mean abs error {mae:.2f}.")
    print(f"Low-rated group: {n_low} players with the lowest predicted OVR+.")
    print(f"{'stat':>20} {'OVR pull':>9} {'stat gap vs rest':>17}")
    for name, b, g in ranked[:10]:
        print(f"{name:>20} {b:>9.2f} {g:>17.1f}")
    top3 = [name for name, *_ in ranked[:3]]
    print(f"Low-rated players are low-rated mostly because of weak {', '.join(top3)}.")
    print(json.dumps({"stats": top3}))
