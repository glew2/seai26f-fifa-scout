"""Step 5: why are the low-rated players low-rated?

Idea: fit the step-2 ridge model (OVR+ from all other columns). Take the
low-rated players (bottom 25% by OVR+). For each stat, raise every low
player's value to the typical (mean) value of the other players and see how
much the model's predicted OVR goes up. Stats with the biggest average gain
are the ones most to blame.
"""
import json

from step1 import load, OVR
from step2 import fit_ridge

LOW_SHARE = 0.25


def blame(rows, low, rest, feats, pred):
    """Average predicted-OVR gain for low players if stat f were typical."""
    base = [pred(rows[i]) for i in low]
    out = {}
    for f in feats:
        ref = sum(rows[i][f] for i in rest) / len(rest)
        gain = sum(pred({**rows[i], f: ref}) - b for i, b in zip(low, base))
        out[f] = (gain / len(low), ref)
    return out


if __name__ == "__main__":
    rows = load()
    feats = [k for k in rows[0] if k != OVR]
    order = sorted(range(len(rows)), key=lambda i: rows[i][OVR])
    k = int(len(rows) * LOW_SHARE)
    low, rest = order[:k], order[k:]
    cut = rows[low[-1]][OVR]

    pred = fit_ridge(rows, feats)
    res = blame(rows, low, rest, feats, pred)
    ranked = sorted(feats, key=lambda f: -res[f][0])

    print(f"Loaded {len(rows)} players. Low-rated = bottom {LOW_SHARE:.0%} "
          f"({len(low)} players, OVR <= {int(cut)}).")
    print("OVR points the low-rated would gain if one stat were typical (model-based):")
    print(f"{'rank':>4} {'stat':<22} {'low mean':>9} {'others':>7} {'OVR gain':>9}")
    for n, f in enumerate(ranked[:10], 1):
        lm = sum(rows[i][f] for i in low) / len(low)
        print(f"{n:>4} {f:<22} {lm:>9.1f} {res[f][1]:>7.1f} {res[f][0]:>+9.2f}")
    print("Answer: low-rated players are held back most by "
          + ", ".join(ranked[:3]) + ".")
    print(json.dumps({"stats": ranked[:3]}))
