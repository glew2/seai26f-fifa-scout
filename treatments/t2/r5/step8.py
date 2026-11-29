"""Step 8: which one stat should each youngster work on to raise his rating (OVR+) the most?"""
import json
from oracle import spent
from step1 import load, MAIN, GK
from step2 import train_ovr_model, predict

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5  # simulated training gain, in rating points (capped at 99)


def gain(w, r, c):
    """Predicted OVR+ rise if stat c goes up by STEP points."""
    better = dict(r, **{c: min(99.0, r[c] + STEP)})
    return predict(w, better) - predict(w, r)


if __name__ == "__main__":
    rows = load()
    w, _, _ = train_ovr_model(rows)  # step 2's rating model from 50 labels
    advice = {}
    print(f"Labelled {spent()} players. Predicted OVR gain from +{STEP} in one stat:")
    print(f"{'row':>5} {'pred OVR':>9} {'best stat':>15} {'gain':>6}")
    for i in YOUNGSTERS:
        r = rows[i]
        best = max(MAIN + GK, key=lambda c: gain(w, r, c))
        advice[str(i)] = best
        print(f"{i:>5} {predict(w, r):>9.1f} {best:>15} {gain(w, r, best):>6.2f}")
    print(json.dumps({"advice": advice}))
