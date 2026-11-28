import statistics as st
from step1 import load
from step2 import FEATS, player_types


def classify(player, rows, cs):
    """Assign a new player (dict of stats) to the nearest player-type centroid."""
    z = []
    for f in FEATS:
        col = [r[f] for r in rows]
        z.append((player[f] - st.fmean(col)) / (st.pstdev(col) or 1.0))
    dist = [sum((a - b) ** 2 for a, b in zip(z, c)) for c in cs]
    j = min(range(len(cs)), key=dist.__getitem__)
    return j, z


def describe(c):
    top = sorted(zip(FEATS, c), key=lambda t: -t[1])[:2]
    return " + ".join(f for f, _ in top)


if __name__ == "__main__":
    data = load()
    lab, cs = player_types(data)
    print("Type descriptions:")
    for j, c in enumerate(cs):
        n = sum(1 for l in lab if l == j)
        print(f"  Type {j}: high {describe(c)} (n={n})")

    print("\nClassifying new players:")
    # Treat a few existing players as "new" and add a hypothetical one
    samples = [data[0], data[1], data[500],
               {**data[0], "PAC": 90, "SHO": 85, "PAS": 70, "DRI": 85,
                "DEF": 30, "PHY": 70, "GK Diving": 10}]
    for p in samples:
        j, z = classify(p, data, cs)
        prof = ", ".join(f"{f} {p[f]:.0f}" for f in FEATS)
        print(f"  [{prof}] -> Type {j} (high {describe(cs[j])})")
