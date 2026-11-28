import math
import random

from step1 import load, PATH

EXCLUDE = {"OVR+", "Age-", "id"}

# Headline stats used to name each cluster
ROLE_NAMES = {
    "PAC": "Pacey winger",
    "SHO": "Finisher",
    "PAS": "Playmaker",
    "DRI": "Dribbler / creator",
    "DEF": "Destroyer",
    "PHY": "Physical powerhouse",
    "GK Diving": "Goalkeeper",
}


def feature_names(players):
    return [k for k in players[0] if k not in EXCLUDE]


def standardize(players, feats):
    n = len(players)
    means, sds = {}, {}
    for f in feats:
        vals = [p[f] for p in players]
        m = sum(vals) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / n) or 1.0
        means[f], sds[f] = m, sd
    X = [[(p[f] - means[f]) / sds[f] for f in feats] for p in players]
    return X, means, sds


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans_once(X, k, rng, max_iter=25):
    # k-means++ seeding
    cents = [list(rng.choice(X))]
    while len(cents) < k:
        ds = [min(d2(x, c) for c in cents) for x in X]
        r = rng.random() * sum(ds)
        acc = 0.0
        for x, d in zip(X, ds):
            acc += d
            if acc >= r:
                cents.append(list(x))
                break
        else:
            cents.append(list(X[-1]))
    labels = [-1] * len(X)
    for _ in range(max_iter):
        new = [min(range(k), key=lambda j: d2(x, cents[j])) for x in X]
        if new == labels:
            break
        labels = new
        dim = len(X[0])
        for j in range(k):
            members = [X[i] for i in range(len(X)) if labels[i] == j]
            if members:
                cents[j] = [sum(m[d] for m in members) / len(members) for d in range(dim)]
    inertia = sum(d2(x, cents[l]) for x, l in zip(X, labels))
    return labels, cents, inertia


def kmeans(X, k, seed=0, restarts=2):
    rng = random.Random(seed)
    best = None
    for _ in range(restarts):
        res = kmeans_once(X, k, rng)
        if best is None or res[2] < best[2]:
            best = res
    return best


def simplified_silhouette(X, labels, cents):
    """Cheap silhouette using distances to centroids instead of all points."""
    total = 0.0
    for x, l in zip(X, labels):
        ds = sorted((math.sqrt(d2(x, c)), j) for j, c in enumerate(cents))
        a = next(d for d, j in ds if j == l)
        b = next(d for d, j in ds if j != l)
        total += (b - a) / max(a, b, 1e-12)
    return total / len(X)


def choose_k(X, k_range=range(4, 8)):
    best = None
    for k in k_range:
        labels, cents, inertia = kmeans(X, k)
        s = simplified_silhouette(X, labels, cents)
        print(f"  k={k}: silhouette {s:.3f}, inertia {inertia:.0f}")
        if best is None or s > best[0]:
            best = (s, k, labels, cents)
    return best[1], best[2], best[3]


def name_clusters(cents, feats):
    """Name each cluster by its strongest headline stat (relative to everyone)."""
    idx = {f: feats.index(f) for f in ROLE_NAMES if f in feats}
    names = []
    for c in cents:
        ranked = sorted(idx, key=lambda f: -c[idx[f]])
        names.append(ranked)
    final = []
    used = set()
    # assign most confident clusters first so names stay unique
    order = sorted(range(len(cents)), key=lambda j: -cents[j][idx[names[j][0]]])
    result = {}
    for j in order:
        for f in names[j]:
            if f not in used:
                used.add(f)
                result[j] = ROLE_NAMES[f]
                break
        else:
            result[j] = f"Type {j}"
    for j in range(len(cents)):
        final.append(result[j])
    return final


def describe(players, labels, cents, feats, names):
    k = len(cents)
    for j in order_by_size(labels, k):
        members = [p for p, l in zip(players, labels) if l == j]
        n = len(members)
        avg_ovr = sum(p["OVR+"] for p in members) / n
        avg_age = sum(p["Age-"] for p in members) / n
        top = sorted(range(len(feats)), key=lambda i: -cents[j][i])[:5]
        top_s = ", ".join(f"{feats[i]} ({cents[j][i]:+.1f})" for i in top)
        print(f"\n[{names[j]}] {n} players, avg OVR {avg_ovr:.1f}, avg age {avg_age:.1f}")
        print(f"  defining traits (z vs all players): {top_s}")
        best = sorted(members, key=lambda p: -p["OVR+"])[:3]
        for p in best:
            print(f"  e.g. row {p['id']:4d}  age {p['Age-']:.0f}  OVR {p['OVR+']:.0f}")


def order_by_size(labels, k):
    counts = [labels.count(j) for j in range(k)]
    return sorted(range(k), key=lambda j: -counts[j])


def classify(player, feats, means, sds, cents, names):
    """Assign a new/unlabelled player to the nearest type."""
    x = [(player[f] - means[f]) / sds[f] for f in feats]
    j = min(range(len(cents)), key=lambda j: d2(x, cents[j]))
    return names[j]


def main():
    players = load(PATH)
    print(f"Loaded {len(players)} players")
    feats = feature_names(players)
    X, means, sds = standardize(players, feats)

    print("\nChoosing number of player types (k-means on standardized attributes):")
    k, labels, cents = choose_k(X)
    names = name_clusters(cents, feats)
    print(f"\nChosen k = {k}")
    describe(players, labels, cents, feats, names)

    print("\nSample assignments:")
    for p in players[:5]:
        print(f"  row {p['id']:4d} -> {classify(p, feats, means, sds, cents, names)}")


if __name__ == "__main__":
    main()
