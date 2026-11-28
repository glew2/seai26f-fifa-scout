import random
from step1 import load, goal_indices


def standardize(rows, cols):
    n = len(rows)
    means = [sum(r[c] for r in rows) / n for c in cols]
    sds = [(sum((r[c] - m) ** 2 for r in rows) / n) ** 0.5 or 1.0 for c, m in zip(cols, means)]
    return [[(r[c] - m) / s for c, m, s in zip(cols, means, sds)] for r in rows]


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans(X, k, iters=50, seed=0):
    rnd = random.Random(seed)
    cents = [rnd.choice(X)]
    while len(cents) < k:  # k-means++ init
        w = [min(d2(x, c) for c in cents) for x in X]
        cents.append(rnd.choices(X, weights=w)[0])
    labels = [0] * len(X)
    for _ in range(iters):
        new = [min(range(k), key=lambda j: d2(x, cents[j])) for x in X]
        if new == labels and _ > 0:
            break
        labels = new
        for j in range(k):
            m = [x for x, l in zip(X, labels) if l == j]
            if m:
                cents[j] = [sum(c) / len(m) for c in zip(*m)]
    return labels, cents


def main(k=6):
    header, rows = load()
    goal_cols = {i for i, _ in goal_indices(header)}
    cols = [i for i in range(len(header)) if i not in goal_cols]
    X = standardize(rows, cols)
    labels, cents = kmeans(X, k)
    ovr = header.index("OVR+")
    age = header.index("Age-")
    print(f"Player types found by clustering {len(rows)} players on {len(cols)} skill columns (k={k}):")
    for j in sorted(range(k), key=lambda j: -labels.count(j)):
        idx = [i for i, l in enumerate(labels) if l == j]
        if not idx:
            continue
        top = sorted(range(len(cols)), key=lambda t: -cents[j][t])[:5]
        avg = lambda c: sum(rows[i][c] for i in idx) / len(idx)
        print(f"\nType {j}: {len(idx)} players, avg OVR {avg(ovr):.1f}, avg age {avg(age):.1f}")
        print("  defining strengths:", ", ".join(f"{header[cols[t]]} ({cents[j][t]:+.1f})" for t in top))
        best = sorted(idx, key=lambda i: -rows[i][ovr])[:3]
        print("  top example rows:", ", ".join(f"{i} (OVR {rows[i][ovr]:.0f})" for i in best))


if __name__ == "__main__":
    main()
