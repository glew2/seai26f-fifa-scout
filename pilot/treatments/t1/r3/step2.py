import math
import os
import random
import statistics

from step1 import load, DATA_PATH

SEED = 7
K_RANGE = range(3, 9)
RESTARTS = 4
SIL_SAMPLE = 300

# Profile features used for clustering (columns that describe playing style).
CORE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
EXTRA = ["Heading Accuracy", "Crossing", "Vision", "Interceptions", "Finishing", "Stamina"]
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]

# Type labels, each tied to a feature whose high value defines it.
TYPE_FEATURES = {
    "Finisher / Striker": ["SHO", "Finishing"],
    "Playmaker": ["PAS", "Vision"],
    "Destroyer / Ball-winner": ["DEF", "Interceptions"],
    "Pacey Dribbler / Winger": ["PAC", "DRI", "Crossing"],
    "Physical / Target Man": ["PHY", "Heading Accuracy"],
    "Engine / Box-to-box": ["Stamina"],
    "Goalkeeper": ["GK"],
}


def build_features(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    names = CORE + EXTRA + ["GK"]
    raw = []
    for r in rows:
        v = [r[idx[c]] for c in CORE + EXTRA]
        v.append(statistics.fmean(r[idx[c]] for c in GK_COLS))
        raw.append(v)
    cols = list(zip(*raw))
    mu = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1.0 for c in cols]
    z = [[(x - mu[j]) / sd[j] for j, x in enumerate(v)] for v in raw]
    return names, raw, z


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans_pp_init(data, k, rng):
    centers = [list(rng.choice(data))]
    dist = [d2(p, centers[0]) for p in data]
    while len(centers) < k:
        total = sum(dist)
        if total == 0:
            centers.append(list(rng.choice(data)))
        else:
            t = rng.random() * total
            acc = 0.0
            pick = len(data) - 1
            for i, d in enumerate(dist):
                acc += d
                if acc >= t:
                    pick = i
                    break
            centers.append(list(data[pick]))
        dist = [min(dd, d2(p, centers[-1])) for dd, p in zip(dist, data)]
    return centers


def kmeans(data, k, rng, iters=50):
    centers = kmeans_pp_init(data, k, rng)
    labels = [-1] * len(data)
    dim = len(data[0])
    for _ in range(iters):
        changed = False
        for i, p in enumerate(data):
            best, bd = 0, float("inf")
            for c, ctr in enumerate(centers):
                d = d2(p, ctr)
                if d < bd:
                    bd, best = d, c
            if labels[i] != best:
                labels[i] = best
                changed = True
        if not changed:
            break
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p, l in zip(data, labels):
            counts[l] += 1
            s = sums[l]
            for j in range(dim):
                s[j] += p[j]
        for c in range(k):
            if counts[c]:
                centers[c] = [x / counts[c] for x in sums[c]]
            else:
                centers[c] = list(rng.choice(data))
    inertia = sum(d2(p, centers[l]) for p, l in zip(data, labels))
    return labels, centers, inertia


def silhouette(data, labels, rng):
    n = len(data)
    sample = rng.sample(range(n), min(SIL_SAMPLE, n))
    pts = [data[i] for i in sample]
    lab = [labels[i] for i in sample]
    ks = sorted(set(lab))
    if len(ks) < 2:
        return -1.0
    scores = []
    for i, p in enumerate(pts):
        sums = {c: 0.0 for c in ks}
        cnt = {c: 0 for c in ks}
        for j, q in enumerate(pts):
            if i == j:
                continue
            sums[lab[j]] += math.sqrt(d2(p, q))
            cnt[lab[j]] += 1
        own = lab[i]
        if cnt[own] == 0:
            continue
        a = sums[own] / cnt[own]
        b = min(sums[c] / cnt[c] for c in ks if c != own and cnt[c])
        scores.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return statistics.fmean(scores)


def label_clusters(names, centers):
    """Name each cluster by its strongest type signal; make names unique."""
    pos = {n: i for i, n in enumerate(names)}
    k = len(centers)
    score = {}
    for c in range(k):
        for t, feats in TYPE_FEATURES.items():
            score[(c, t)] = statistics.fmean(centers[c][pos[f]] for f in feats)
    result = {}
    used = set()
    pairs = sorted(score.items(), key=lambda kv: -kv[1])
    for (c, t), _ in pairs:
        if c in result or t in used:
            continue
        result[c] = t
        used.add(t)
    for c in range(k):
        if c not in result:
            best = max(TYPE_FEATURES, key=lambda t: score[(c, t)])
            result[c] = best + " (variant)"
    return result


def main():
    header, rows = load(DATA_PATH)
    idx = {h: i for i, h in enumerate(header)}
    names, raw, z = build_features(header, rows)
    n = len(rows)
    rng = random.Random(SEED)

    print(f"Players: {n}; clustering on {len(names)} style features: {', '.join(names)}")
    print()
    print("Choosing number of types (silhouette, higher is better):")
    best = None
    for k in K_RANGE:
        run = min((kmeans(z, k, rng) for _ in range(RESTARTS)), key=lambda t: t[2])
        sil = silhouette(z, run[0], random.Random(SEED))
        print(f"  k={k}: silhouette={sil:.3f}, inertia={run[2]:.0f}")
        # Slight preference for richer typologies: require at least 5 types
        # unless silhouette is clearly better.
        adj = sil + (0.02 if k >= 5 else 0.0)
        if best is None or adj > best[0]:
            best = (adj, k, run, sil)
    _, k, (labels, centers, _), sil = best
    print(f"Chosen k={k} (silhouette {sil:.3f})")

    cname = label_clusters(names, centers)

    members = {c: [] for c in range(k)}
    for i, l in enumerate(labels):
        members[l].append(i)

    ovr_i, age_i = idx["OVR+"], idx["Age-"]
    print()
    print("=== Player types ===")
    for c in sorted(range(k), key=lambda c: -len(members[c])):
        m = members[c]
        if not m:
            continue
        ovr = statistics.fmean(rows[i][ovr_i] for i in m)
        age = statistics.fmean(rows[i][age_i] for i in m)
        order = sorted(range(len(names)), key=lambda j: -centers[c][j])
        strong = ", ".join(f"{names[j]} ({statistics.fmean(raw[i][j] for i in m):.0f})"
                           for j in order[:3])
        weak = ", ".join(names[j] for j in order[-2:])
        print(f"\n[{cname[c]}]  {len(m)} players ({100 * len(m) / n:.1f}%)")
        print(f"  avg OVR {ovr:.1f}, avg age {age:.1f}")
        print(f"  strongest: {strong}")
        print(f"  weakest:   {weak}")
        # Most typical players = closest to the cluster centre.
        typical = sorted(m, key=lambda i: d2(z[i], centers[c]))[:3]
        print("  typical players (CSV row: age/OVR): " +
              ", ".join(f"{i + 2}: {rows[i][age_i]:.0f}/{rows[i][ovr_i]:.0f}" for i in typical))
        # Best young prospect of this type.
        young = [i for i in m if rows[i][age_i] <= 21]
        if young:
            top = max(young, key=lambda i: rows[i][ovr_i])
            print(f"  top young prospect (<=21): row {top + 2}, age {rows[top][age_i]:.0f}, "
                  f"OVR {rows[top][ovr_i]:.0f}")

    print()
    print("Types are data-driven groups; labels are inferred from each group's strongest attributes.")


if __name__ == "__main__":
    main()
