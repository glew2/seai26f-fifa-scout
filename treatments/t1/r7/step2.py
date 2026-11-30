"""Step 2: guess a player's overall rating (OVR) from his stats.

1. Pick 50 varied players from the scouting file (k-means on the free stats)
   and buy their labels.
2. Describe each player by his stats plus "position composites": weighted
   averages of the stats that matter for each position (approximate, hand-set).
3. Fit several kernel ridge models, score each by leave-one-out error, and
   average the best few to guess the 200 new players.
"""
import csv
import json
import math
import random
import statistics

from oracle import label, BudgetSpent

POOL = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"
BUDGET = 50
BEST_MODELS = 5

GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
FACE_COLS = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK_SHARED = ["Reactions", "Composure"]  # general stats kept for goalkeepers

POSITIONS = {
    "striker": {"Finishing": 18, "Positioning": 13, "Shot Power": 10, "Heading Accuracy": 10,
                "Ball Control": 10, "Reactions": 8, "Dribbling": 7, "Short Passing": 5,
                "Sprint Speed": 5, "Strength": 5, "Acceleration": 4, "Long Shots": 3,
                "Volleys": 2, "Penalties": 2},
    "winger": {"Dribbling": 16, "Ball Control": 14, "Finishing": 10, "Crossing": 9,
               "Short Passing": 9, "Positioning": 9, "Acceleration": 7, "Reactions": 7,
               "Sprint Speed": 6, "Vision": 6, "Long Shots": 4, "Agility": 3},
    "midfield": {"Short Passing": 17, "Ball Control": 14, "Long Passing": 13, "Vision": 13,
                 "Dribbling": 9, "Reactions": 8, "Positioning": 8, "Stamina": 6,
                 "Long Shots": 6, "Interceptions": 3, "Standing Tackle": 3},
    "holding": {"Interceptions": 14, "Short Passing": 14, "Standing Tackle": 12,
                "Long Passing": 10, "Ball Control": 10, "Def Awareness": 9, "Reactions": 7,
                "Stamina": 6, "Sliding Tackle": 5, "Aggression": 5, "Strength": 4,
                "Vision": 4},
    "centre_back": {"Standing Tackle": 17, "Def Awareness": 14, "Interceptions": 13,
                    "Sliding Tackle": 10, "Heading Accuracy": 10, "Strength": 10,
                    "Aggression": 7, "Short Passing": 5, "Reactions": 5, "Ball Control": 4,
                    "Jumping": 3, "Sprint Speed": 2},
    "full_back": {"Sliding Tackle": 14, "Interceptions": 12, "Standing Tackle": 11,
                  "Crossing": 9, "Def Awareness": 8, "Stamina": 8, "Reactions": 8,
                  "Sprint Speed": 7, "Short Passing": 7, "Ball Control": 7,
                  "Acceleration": 5, "Heading Accuracy": 4},
}
KEEPER = {"GK Diving": 21, "GK Handling": 21, "GK Positioning": 21, "GK Reflexes": 21,
          "Reactions": 11, "GK Kicking": 5}


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def is_keeper(row):
    # Keepers have whole-number GK stats and very weak tackling and finishing.
    gk = [number(row[c]) for c in GK_COLS]
    whole = all(v is not None and v == int(v) for v in gk)
    tackle = number(row["Standing Tackle"])
    finish = number(row["Finishing"])
    return whole and (tackle is None or tackle < 35) and (finish is None or finish < 35)


def composite(row, weights, means):
    total = 0.0
    for name, w in weights.items():
        v = number(row[name])
        total += w * (means[name] if v is None else v)
    return total / sum(weights.values())


def describe(rows, names, means, sds):
    """Turn each row into (stat features, position features, best composite)."""
    out = []
    for row in rows:
        keeper = is_keeper(row)
        stats = []
        for n in names:
            v = number(row[n])
            z = 0.0 if v is None else (v - means[n]) / sds[n]
            if keeper and n not in GK_SHARED:
                z = 0.0
            stats.append(z)
        for n in GK_COLS:
            v = number(row[n])
            stats.append((v - 65.0) / 8.0 if keeper and v is not None else 0.0)
        if keeper:
            best = composite(row, KEEPER, means)
            gaps = [0.0] * len(POSITIONS)
        else:
            comps = [composite(row, w, means) for w in POSITIONS.values()]
            best = max(comps)
            gaps = [(c - best) / 8.0 for c in comps]
        out.append((stats, gaps + [1.0 if keeper else 0.0], best))
    return out


def vector(item, weight):
    stats, extra, best = item
    return ([0.15 * v for v in stats] + [0.4 * v for v in extra]
            + [weight * (best - 65.0) / 8.0])


def sqdist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def choose(points, k, seed=1):
    """k-means, then take the real player closest to each cluster centre."""
    rng = random.Random(seed)
    centres = [points[rng.randrange(len(points))]]
    near = [sqdist(p, centres[0]) for p in points]
    while len(centres) < k:
        c = points[rng.choices(range(len(points)), weights=near)[0]]
        centres.append(c)
        near = [min(d, sqdist(p, c)) for d, p in zip(near, points)]
    for _ in range(12):
        groups = [[] for _ in centres]
        for p in points:
            groups[min(range(k), key=lambda j: sqdist(p, centres[j]))].append(p)
        centres = [[statistics.fmean(col) for col in zip(*g)] if g else centres[j]
                   for j, g in enumerate(groups)]
    chosen = []
    for c in centres:
        chosen.append(min((i for i in range(len(points)) if i not in chosen),
                          key=lambda i: sqdist(points[i], c)))
    return chosen


def invert(a):
    n = len(a)
    m = [a[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        pivot = m[c][c]
        m[c] = [v / pivot for v in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]
                m[r] = [v - f * u for v, u in zip(m[r], m[c])]
    return [row[n:] for row in m]


def kernel(a, b, rbf):
    return sum(p * q for p, q in zip(a, b)) + rbf * math.exp(-sqdist(a, b) / 8.0)


def fit(xs, ys, rbf, lam):
    """Kernel ridge. Returns (leave-one-out errors, weights, mean rating)."""
    n = len(xs)
    mean = statistics.fmean(ys)
    # The constant 10 lets the model learn its own intercept.
    a = [[kernel(xs[i], xs[j], rbf) + 10.0 + (lam if i == j else 0.0)
          for j in range(n)] for i in range(n)]
    inv = invert(a)
    alpha = [sum(v * (y - mean) for v, y in zip(row, ys)) for row in inv]
    loo = [alpha[i] / inv[i][i] for i in range(n)]
    return loo, alpha, mean


def main():
    pool, new = read(POOL), read(NEW)
    names = [n for n in pool[0] if not n.endswith(("+", "-")) and n not in GK_COLS]
    means, sds = {}, {}
    for n in names + GK_COLS:
        known = [v for v in (number(r[n]) for r in pool) if v is not None]
        means[n] = statistics.fmean(known)
        sds[n] = statistics.pstdev(known) or 1.0
    # Face stats mean something else for keepers; describe() zeroes them there.
    pool_items = describe(pool, names, means, sds)
    new_items = describe(new, names, means, sds)

    ids, ys = [], []
    for i in choose([vector(it, 1.0) for it in pool_items], min(BUDGET, len(pool))):
        try:
            ys.append(label(i)["OVR+"])
            ids.append(i)
        except BudgetSpent:
            break

    if len(ids) < 5:
        print("Too few labels to train; guessing from the position composites.")
        guesses = [round(item[2], 1) for item in new_items]
        print(json.dumps({"guesses": guesses}))
        return

    models = []
    for weight in (0.7, 1.5, 3.0):
        xs = [vector(pool_items[i], weight) for i in ids]
        for rbf in (0.0, 0.3, 1.0):
            for lam in (0.01, 0.03, 0.1, 0.3, 1.0):
                loo, alpha, mean = fit(xs, ys, rbf, lam)
                error = statistics.fmean(e * e for e in loo)
                models.append((error, weight, rbf, lam, xs, alpha, mean, loo))
    models.sort(key=lambda m: m[0])
    top = models[:BEST_MODELS]

    totals = [0.0] * len(new)
    for _, weight, rbf, _, xs, alpha, mean, _ in top:
        for k, item in enumerate(new_items):
            x = vector(item, weight)
            totals[k] += mean + sum(a * (kernel(x, t, rbf) + 10.0)
                                    for a, t in zip(alpha, xs))
    guesses = [round(min(99.0, max(40.0, t / len(top))), 1) for t in totals]

    # Leave-one-out check: each labelled player guessed from the other labels.
    loo = [statistics.fmean(m[7][i] for m in top) for i in range(len(ids))]
    mae = statistics.fmean(abs(e) for e in loo)
    baseline = statistics.fmean(abs(y - statistics.fmean(ys)) for y in ys)
    print(f"Trained on {len(ids)} bought labels.")
    print(f"Leave-one-out typical error: {mae:.2f} rating points "
          f"(always guessing the average: {baseline:.2f}).")
    print("This is slightly optimistic, as the models were picked using it.\n")

    print("Sample of labelled players (guessed without their own label):")
    print(f"{'row':>5} {'true':>6} {'guess':>6}")
    for i, y, e in list(zip(ids, ys, loo))[:10]:
        print(f"{i:>5} {y:>6.0f} {y - e:>6.1f}")

    print("\nGuesses for the new players (row: OVR):")
    for start in range(0, len(guesses), 8):
        print("  ".join(f"{k:>3}: {guesses[k]:4.1f}"
                        for k in range(start, min(start + 8, len(guesses)))))
    print()
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
