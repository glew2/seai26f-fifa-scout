"""Step 8: Which one stat should each youngster work on to raise his rating most?

Approach: reuse step2's ridge model (OVR from all other stats), fit on every
player. For each youngster and each trainable stat (everything except OVR+ and
Age-), imagine he lifts that stat to a realistic target: the 90th percentile
of all players (no change if he is already there). The stat whose lift raises
his predicted OVR the most is the advice. Using the player's own gap to the
target makes the answer depend on his current profile.
"""
import json

from step1 import load_rows
from step2 import fit_ridge, TARGET

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
TARGET_PCT = 90  # realistic goal: reach the top 10% of all players in that stat


def main():
    rows = load_rows()
    feats = [k for k in rows[0] if k != TARGET]
    trainable = [f for f in feats if f != "Age-"]
    predict = fit_ridge(rows, feats)
    goal = {f: sorted(r[f] for r in rows)[int(len(rows) * TARGET_PCT / 100)]
            for f in trainable}

    print(f"Loaded {len(rows)} players; goal = {TARGET_PCT}th percentile of each stat.")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'model':>6} {'work on':>20} "
          f"{'now':>6} {'goal':>6} {'OVR gain':>8}")
    advice = {}
    for i in YOUNGSTERS:
        r = rows[i]
        base = predict(r)
        gain = {f: predict({**r, f: max(r[f], goal[f])}) - base for f in trainable}
        best = max(trainable, key=lambda f: (gain[f], -trainable.index(f)))
        advice[str(i)] = best
        print(f"{i:>5} {int(r['Age-']):>4} {int(r[TARGET]):>4} {base:>6.1f} {best:>20} "
              f"{r[best]:>6.1f} {max(r[best], goal[best]):>6.1f} {gain[best]:>+8.2f}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
