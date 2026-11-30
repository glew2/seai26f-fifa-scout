"""Step 8: for each youngster, which single stat should he train to raise his rating (OVR+) the most?"""
import json

from step1 import load, buy
from step2 import feats, spread, fit
from step5 import GOALS

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5  # a realistic training gain, in attribute points (capped at 99)
SKIP = set(GOALS) | {"Weak foot", "Skill moves"}  # 1-5 star scales, not trainable points


def gains(model, r, cols):
    """Predicted OVR rise if this player improved one stat by STEP points, all else equal."""
    base = model(feats(r))
    out = {}
    for c in cols:
        s = dict(r)
        s[c] = min(99.0, r[c] + STEP)
        out[c] = model(feats(s)) - base
    return base, out


def main():
    rows = load()
    labels = buy(spread(rows))
    ids = list(labels)
    model = fit([feats(rows[i]) for i in ids], [labels[i]["OVR+"] for i in ids])
    cols = [c for c in rows[0] if c not in SKIP]
    print(f"Labelled {len(ids)} players; OVR model from step 2. "
          f"Testing +{STEP} points on each of {len(cols)} stats per youngster.")

    advice = {}
    print(f"{'row':>5} {'predOVR':>8} {'best stat':>20} {'gain':>6}   runner-up")
    for i in YOUNGSTERS:
        base, g = gains(model, rows[i], cols)
        order = sorted(cols, key=lambda c: -g[c])
        best, second = order[0], order[1]
        advice[str(i)] = best
        print(f"{i:>5} {base:>8.1f} {best:>20} {g[best]:>+6.2f}   {second} ({g[second]:+.2f})")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
