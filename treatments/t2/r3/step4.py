from step1 import load, goal_indices
from step2 import standardize, kmeans, d2

K = 6


def classify(x, cents):
    """Index of the nearest cluster centroid for a standardized stat vector."""
    return min(range(len(cents)), key=lambda j: d2(x, cents[j]))


def main():
    header, rows = load()
    goal_cols = {i for i, _ in goal_indices(header)}
    cols = [i for i in range(len(header)) if i not in goal_cols]
    ovr, age = header.index("OVR+"), header.index("Age-")

    # Demo: treat the last 5 players as "new" and cluster the rest.
    known, new = rows[:-5], rows[-5:]
    X = standardize(known + new, cols)  # same scaling for known and new players
    Xk, Xn = X[:len(known)], X[len(known):]
    labels, cents = kmeans(Xk, K)

    for n, (x, r) in enumerate(zip(Xn, new)):
        j = classify(x, cents)
        idx = [i for i, l in enumerate(labels) if l == j]
        top = sorted(range(len(cols)), key=lambda t: -cents[j][t])[:5]
        print(f"New player {n + 1} (OVR {r[ovr]:.0f}, age {r[age]:.0f}) -> Type {j}")
        print(f"  type size {len(idx)}, avg OVR {sum(known[i][ovr] for i in idx) / len(idx):.1f}, "
              f"avg age {sum(known[i][age] for i in idx) / len(idx):.1f}")
        print("  type strengths:", ", ".join(f"{header[cols[t]]} ({cents[j][t]:+.1f})" for t in top))
        print("  this player's best stats:", ", ".join(
            f"{header[cols[t]]} ({x[t]:+.1f})"
            for t in sorted(range(len(cols)), key=lambda t: -x[t])[:3]))


if __name__ == "__main__":
    main()
