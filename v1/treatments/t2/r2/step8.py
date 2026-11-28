"""Step 8: which one stat should each youngster work on to raise his rating most?

Reuses step2's ridge model (OVR+ from all other columns), like step5 does, to
get the OVR points gained per +1 on each column. A realistic training gain is
the same effort for every stat: half a standard deviation (in the data). It is
capped by the player's headroom, which is the best value seen in fifa1000.csv.
The advice for each player is the stat with the largest expected OVR gain:
  gain(col) = effect of +1 on col * min(0.5 * sd(col), max(col) - player's col)
Some columns cannot be trained and are left out:
  - Age-
  - the summary face stats PAC..PHY, which are built from the sub-stats
  - GK stats for outfield players (their GK values are filled-in decimals)
"""
import json
import statistics

from step1 import load
from step2 import fit, TARGET

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
FACE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}
STEP_SD = 0.5


def trainable(r, feats):
    gk = all(r[c] == round(r[c]) for c in feats if c.startswith("GK"))
    return [c for c in feats if c != "Age-" and c not in FACE
            and (gk or not c.startswith("GK"))]


def main():
    rows = load()
    feats = [k for k in rows[0] if k != TARGET]
    predict = fit(rows, feats)
    sd = {c: statistics.pstdev([r[c] for r in rows]) for c in feats}
    top = {c: max(r[c] for r in rows) for c in feats}

    print(f"Best stat to train (gain from +{STEP_SD} sd, capped at best seen value):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'stat':>20} {'now':>6} {'OVR gain':>9}")
    advice = {}
    for i in YOUNGSTERS:
        r = rows[i]
        p0 = predict(r)
        gains = []
        for c in trainable(r, feats):
            step = min(STEP_SD * sd[c], max(0.0, top[c] - r[c]))
            gains.append((predict({**r, c: r[c] + step}) - p0, c))
        g, c = max(gains)
        advice[str(i)] = c
        print(f"{i:>5} {int(r['Age-']):>4} {int(r[TARGET]):>4} {c:>20} {r[c]:>6.0f} {g:>9.2f}")

    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
