import random
import statistics

from step1 import load, goals


def kmeans(points, k, rng, iters=50):
    cents = rng.sample(points, k)
    for _ in range(iters):
        labels = [min(range(k), key=lambda c: sum((a - b) ** 2 for a, b in zip(p, cents[c])))
                  for p in points]
        new = []
        for c in range(k):
            mem = [p for p, l in zip(points, labels) if l == c]
            new.append([statistics.fmean(col) for col in zip(*mem)] if mem else cents[c])
        if new == cents:
            break
        cents = new
    cost = sum(sum((a - b) ** 2 for a, b in zip(p, cents[l])) for p, l in zip(points, labels))
    return cost, labels, cents


def main(k=6):
    header, rows = load()
    goal_idx = {i for i, _ in goals(header)}
    feats = [i for i in range(len(header)) if i not in goal_idx]
    cols = [[r[i] for r in rows] for i in feats]
    mu = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1 for c in cols]
    points = [[(r[i] - m) / s for i, m, s in zip(feats, mu, sd)] for r in rows]

    rng = random.Random(0)
    cost, labels, cents = min((kmeans(points, k, rng) for _ in range(5)), key=lambda t: t[0])

    ovr_i, age_i = header.index("OVR+"), header.index("Age-")
    print(f"Player types found by k-means (k={k}) on skill attributes:")
    for c in sorted(range(k), key=lambda c: -sum(l == c for l in labels)):
        mem = [rows[j] for j, l in enumerate(labels) if l == c]
        if not mem:
            continue
        order = sorted(range(len(feats)), key=lambda j: -cents[c][j])
        high = ", ".join(f"{header[feats[j]]} ({cents[c][j]:+.1f})" for j in order[:4])
        low = ", ".join(f"{header[feats[j]]} ({cents[c][j]:+.1f})" for j in order[-2:])
        print(f"\nType {c + 1}: {len(mem)} players, "
              f"avg OVR {statistics.fmean(r[ovr_i] for r in mem):.1f}, "
              f"avg age {statistics.fmean(r[age_i] for r in mem):.1f}")
        print(f"  strongest: {high}")
        print(f"  weakest:   {low}")


if __name__ == "__main__":
    main()
