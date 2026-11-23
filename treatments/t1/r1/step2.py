import math
import random
import statistics

from step1 import load, DATA_PATH, OVR, AGE

# Columns that describe playing style (exclude the goals OVR/Age and the
# coarse summary PAC..PHY, which are redundant with the detailed attributes).
EXCLUDE = {OVR, AGE, "PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "_id", "_z"}

GROUPS = {
    "Finisher": ["Positioning", "Finishing", "Shot Power", "Volleys", "Long Shots", "Penalties"],
    "Playmaker": ["Vision", "Short Passing", "Long Passing", "Curve", "Crossing", "Free Kick Accuracy"],
    "Destroyer": ["Interceptions", "Def Awareness", "Standing Tackle", "Sliding Tackle"],
    "Powerhouse": ["Strength", "Aggression", "Jumping", "Heading Accuracy", "Stamina"],
    "Dribbler/Winger": ["Acceleration", "Sprint Speed", "Dribbling", "Agility", "Balance", "Ball Control"],
    "Goalkeeper": ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"],
}


def feature_names(players):
    return [k for k in players[0] if k not in EXCLUDE]


def standardize(players, feats):
    stats = {}
    for f in feats:
        vals = [p[f] for p in players]
        m = statistics.fmean(vals)
        s = statistics.pstdev(vals) or 1.0
        stats[f] = (m, s)
    X = [[(p[f] - stats[f][0]) / stats[f][1] for f in feats] for p in players]
    return X, stats


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans(X, k, rng, iters=60):
    # k-means++ seeding
    centers = [X[rng.randrange(len(X))][:]]
    while len(centers) < k:
        ds = [min(d2(x, c) for c in centers) for x in X]
        tot = sum(ds)
        r = rng.random() * tot
        acc = 0.0
        pick = len(X) - 1
        for i, d in enumerate(ds):
            acc += d
            if acc >= r:
                pick = i
                break
        centers.append(X[pick][:])
    labels = [-1] * len(X)
    for _ in range(iters):
        new = [min(range(k), key=lambda c: d2(x, centers[c])) for x in X]
        if new == labels:
            break
        labels = new
        dim = len(X[0])
        for c in range(k):
            members = [X[i] for i in range(len(X)) if labels[i] == c]
            if members:
                centers[c] = [sum(m[j] for m in members) / len(members) for j in range(dim)]
    inertia = sum(d2(x, centers[l]) for x, l in zip(X, labels))
    return labels, centers, inertia


def best_kmeans(X, k, seed=0, restarts=5):
    rng = random.Random(seed + k)
    best = None
    for _ in range(restarts):
        res = kmeans(X, k, rng)
        if best is None or res[2] < best[2]:
            best = res
    return best


def silhouette(X, labels, k, sample=300, seed=1):
    rng = random.Random(seed)
    idx = rng.sample(range(len(X)), min(sample, len(X)))
    total = 0.0
    for i in idx:
        sums = [0.0] * k
        cnt = [0] * k
        for j in idx:
            if i == j:
                continue
            sums[labels[j]] += math.sqrt(d2(X[i], X[j]))
            cnt[labels[j]] += 1
        own = labels[i]
        if cnt[own] == 0:
            continue
        a = sums[own] / cnt[own]
        others = [sums[c] / cnt[c] for c in range(k) if c != own and cnt[c]]
        if not others:
            continue
        b = min(others)
        total += (b - a) / max(a, b) if max(a, b) else 0.0
    return total / len(idx)


def name_clusters(centers, feats):
    pos = {f: i for i, f in enumerate(feats)}
    names = []
    for c in centers:
        scores = {}
        for g, cols in GROUPS.items():
            vals = [c[pos[f]] for f in cols if f in pos]
            scores[g] = statistics.fmean(vals) if vals else -9
        ranked = sorted(scores, key=scores.get, reverse=True)
        names.append(ranked)
    final = []
    used = set()
    for ranked in names:
        label = ranked[0]
        if label in used:
            label = f"{ranked[0]}/{ranked[1]}"
        n = 2
        base = label
        while label in used:
            label = f"{base} #{n}"
            n += 1
        used.add(label)
        final.append(label)
    return final


def find_types(players, k_range=range(4, 9)):
    feats = feature_names(players)
    X, stats = standardize(players, feats)
    best = None
    print("Choosing number of types (silhouette, higher is better):")
    for k in k_range:
        labels, centers, _ = best_kmeans(X, k)
        sil = silhouette(X, labels, k)
        print(f"  k={k}: {sil:.3f}")
        if best is None or sil > best[0]:
            best = (sil, k, labels, centers)
    _, k, labels, centers = best
    names = name_clusters(centers, feats)
    return k, labels, centers, names, feats, stats


def classify(player, centers, names, feats, stats):
    x = [(player[f] - stats[f][0]) / stats[f][1] for f in feats]
    c = min(range(len(centers)), key=lambda i: d2(x, centers[i]))
    return names[c]


def main():
    players = load(DATA_PATH)
    print(f"Loaded {len(players)} players\n")
    k, labels, centers, names, feats, stats = find_types(players)
    print(f"\nUsing k={k} player types\n")

    for p, l in zip(players, labels):
        p["_type"] = names[l]

    order = sorted(range(k), key=lambda c: -labels.count(c))
    for c in order:
        members = [p for p, l in zip(players, labels) if l == c]
        top = sorted(range(len(feats)), key=lambda j: centers[c][j], reverse=True)[:5]
        top_s = ", ".join(f"{feats[j]} ({centers[c][j]:+.1f})" for j in top)
        best = sorted(members, key=lambda p: (-p[OVR], p[AGE]))[:3]
        print(f"== {names[c]} ==  players: {len(members)}")
        print(f"   avg OVR {statistics.fmean(p[OVR] for p in members):.1f}, "
              f"avg age {statistics.fmean(p[AGE] for p in members):.1f}")
        print(f"   defining traits (z-score): {top_s}")
        print("   top examples (row, age, OVR): " +
              "; ".join(f"#{p['_id']} ({int(p[AGE])}, {int(p[OVR])})" for p in best))
        print()

    # Best young prospect per type
    print("Best young prospect in each type (age <= 21, highest OVR):")
    for c in order:
        young = [p for p, l in zip(players, labels) if l == c and p[AGE] <= 21]
        if young:
            p = max(young, key=lambda p: p[OVR])
            print(f"  {names[c]:<28} row {p['_id']:>4}  age {int(p[AGE])}  OVR {int(p[OVR])}")
        else:
            print(f"  {names[c]:<28} none")


if __name__ == "__main__":
    main()
