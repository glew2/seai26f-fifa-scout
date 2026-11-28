"""Step 5: Why are the low-rated players low-rated?

Approach: take the bottom quarter of players by OVR as "low-rated". Fit
step2's ridge model (OVR from all other stats) on every player. For each stat,
start from an average player, swap in that stat's low-rated group average,
and see how much the predicted OVR changes. The model is linear, so each
change is that stat's share of the rating gap. The stats with the most
negative shares are the most to blame.
"""
import json

from step1 import load_rows
from step2 import fit_ridge, TARGET

LOW_FRACTION = 0.25  # bottom quarter by OVR counts as "low-rated"


def main():
    rows = load_rows()
    feats = [k for k in rows[0] if k != TARGET]
    rows_by_ovr = sorted(rows, key=lambda r: r[TARGET])
    low = rows_by_ovr[:int(len(rows) * LOW_FRACTION)]

    def mean(group, f):
        return sum(r[f] for r in group) / len(group)

    avg = {f: mean(rows, f) for f in feats}
    low_avg = {f: mean(low, f) for f in feats}

    predict = fit_ridge(rows, feats)
    base = predict(avg)
    share = {f: predict({**avg, f: low_avg[f]}) - base for f in feats}
    blame = sorted(feats, key=lambda f: share[f])

    gap = mean(low, TARGET) - mean(rows, TARGET)
    print(f"Loaded {len(rows)} players; low-rated = bottom {len(low)} by OVR "
          f"(OVR <= {int(low[-1][TARGET])}).")
    print(f"Low-rated players average {gap:+.2f} OVR vs all players "
          f"(model explains {sum(share.values()):+.2f}).")
    print("Stats that pull their rating down most (OVR points lost):")
    print(f"{'stat':>20} {'all avg':>8} {'low avg':>8} {'OVR effect':>10}")
    for f in blame[:10]:
        print(f"{f:>20} {avg[f]:>8.1f} {low_avg[f]:>8.1f} {share[f]:>+10.2f}")
    print(json.dumps({"stats": blame[:3]}))


if __name__ == "__main__":
    main()
