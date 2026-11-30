"""Step 5: why are the low-rated players low-rated? Find the stats they lack most."""
import json

from oracle import label, spent
from step1 import load, features, standardize, BUDGET
from step3 import pearson
from step4 import mean_sd


def blame_stats(k=3):
    head, data = load()
    Fp = standardize([features(r) for r in data])

    # Label a spread of players along overall skill (as in steps 2 and 4)
    order = sorted(range(len(data)), key=lambda i: Fp[i][0] + Fp[i][1])
    step = len(order) / BUDGET
    ids = sorted({order[int(step * (j + 0.5))] for j in range(BUDGET)})
    ovr = [label(i)["OVR+"] for i in ids]

    # Low-rated = bottom third of the labelled players
    rank = sorted(range(len(ids)), key=lambda j: ovr[j])
    low = set(rank[:len(ids) // 3])

    rows = []
    for c in (h for h in head if h[-1] not in "+-"):
        m, sd = mean_sd([r[c] for r in data if r[c] is not None])
        z = [((data[i][c] if data[i][c] is not None else m) - m) / sd for i in ids]
        zl = [z[j] for j in range(len(ids)) if j in low]
        zr = [z[j] for j in range(len(ids)) if j not in low]
        gap = sum(zr) / len(zr) - sum(zl) / len(zl)  # how far low players fall short
        r = pearson(z, ovr)
        rows.append((gap * max(r, 0.0), c, sum(zl) / len(zl), gap, r))
    rows.sort(reverse=True)
    return rows, k


if __name__ == "__main__":
    rows, k = blame_stats()
    print(f"Labelled {spent()} players (spread over skill level); low-rated = bottom third.")
    print(f"{'stat':>20} {'low z':>7} {'gap':>6} {'r(OVR)':>7} {'blame':>6}")
    for b, c, zl, gap, r in rows[:10]:
        print(f"{c:>20} {zl:>7.2f} {gap:>6.2f} {r:>7.2f} {b:>6.2f}")
    top = [c for _, c, *_ in rows[:k]]
    print("Low-rated players are held back most by:", ", ".join(top))
    print(json.dumps({"stats": top}))
