"""Step 5: why are the low-rated players low-rated? Find the free stats where they fall furthest behind."""
import json
from oracle import spent
from step1 import load
from step2 import train_ovr_model
from step3 import pearson

LOW_SHARE = 1 / 3  # bottom third of the labelled sample by OVR+ counts as "low-rated"


if __name__ == "__main__":
    rows = load()
    # Reuse step 2's labelled sample: players spread evenly across the free-stat range.
    _, picks, ovr = train_ovr_model(rows)
    cols = list(rows[0])

    # Put every free column on a common scale using the whole pool (free to read).
    scale = {}
    for c in cols:
        v = [r[c] for r in rows]
        m = sum(v) / len(v)
        scale[c] = (m, (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5 or 1.0)
    z = lambda i, c: (rows[i][c] - scale[c][0]) / scale[c][1]

    by_ovr = sorted(range(len(picks)), key=lambda n: ovr[n])
    cut = max(1, int(LOW_SHARE * len(picks)))
    low = [picks[n] for n in by_ovr[:cut]]
    rest = [picks[n] for n in by_ovr[cut:]]
    print(f"Labelled {spent()} players. Low-rated: {len(low)} players with OVR <= "
          f"{ovr[by_ovr[cut - 1]]:.0f}; compared with the other {len(rest)}.")

    # Shortfall: how many pool standard deviations the low-rated group trails the rest.
    gap = {c: sum(z(i, c) for i in rest) / len(rest) - sum(z(i, c) for i in low) / len(low)
           for c in cols}
    corr = {c: pearson([rows[i][c] for i in picks], ovr) for c in cols}
    ranked = sorted(cols, key=lambda c: -gap[c])

    print(f"{'stat':>20} {'shortfall (sd)':>15} {'corr with OVR':>14}")
    for c in ranked[:10]:
        print(f"{c:>20} {gap[c]:>15.2f} {corr[c]:>14.2f}")
    top = ranked[:3]
    print("Low-rated players trail most in: " + ", ".join(top) + ".")
    print(json.dumps({"stats": top}))
