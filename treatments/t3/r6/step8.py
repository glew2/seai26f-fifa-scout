"""Step 8: which one stat should each youngster work on to raise his rating (OVR+) the most?

A rating depends on the position played, so each player is given the position whose key
stats suit him best. For each position, a model of OVR+ starts from common football
knowledge about which stats matter and is corrected by at most 50 bought labels.
The advice is the stat whose rise by a few points adds the most predicted rating.
"""
import json

import numpy as np
from sklearn.linear_model import LinearRegression

from oracle import label, spent, BudgetSpent
from step2 import DATA, GK, read, matrix

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
STEP = 5
BOOT = 200
OTHER_WEIGHT = 0.03  # how much a player of another position counts
STRENGTHS = [100.0, 300.0, 1000.0, 3000.0, 10000.0]  # trust in the starting knowledge
SEED = 1
SKIP = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Weak foot", "Skill moves"]

# Starting knowledge: rough importance of stats by position (an assumption, not data).
TEMPLATES = {
    "striker": {"Finishing": 18, "Positioning": 13, "Shot Power": 10, "Heading Accuracy": 9,
                "Ball Control": 10, "Reactions": 9, "Dribbling": 7, "Strength": 5,
                "Sprint Speed": 5, "Acceleration": 4, "Short Passing": 5, "Long Shots": 3},
    "winger": {"Dribbling": 16, "Ball Control": 14, "Finishing": 10, "Positioning": 9,
               "Short Passing": 9, "Crossing": 9, "Reactions": 8, "Acceleration": 7,
               "Sprint Speed": 6, "Vision": 6, "Long Shots": 4, "Agility": 3},
    "playmaker": {"Short Passing": 16, "Ball Control": 15, "Vision": 14, "Dribbling": 13,
                  "Positioning": 9, "Reactions": 8, "Finishing": 7, "Long Shots": 5,
                  "Long Passing": 4, "Acceleration": 4, "Agility": 3},
    "central midfield": {"Short Passing": 17, "Ball Control": 14, "Long Passing": 13,
                         "Vision": 12, "Reactions": 9, "Dribbling": 8, "Positioning": 6,
                         "Stamina": 6, "Interceptions": 5, "Standing Tackle": 5},
    "defensive midfield": {"Short Passing": 14, "Interceptions": 14, "Standing Tackle": 12,
                           "Ball Control": 10, "Long Passing": 10, "Def Awareness": 9,
                           "Reactions": 8, "Stamina": 6, "Sliding Tackle": 5,
                           "Aggression": 5, "Strength": 4},
    "centre back": {"Standing Tackle": 17, "Def Awareness": 15, "Interceptions": 13,
                    "Heading Accuracy": 10, "Sliding Tackle": 10, "Strength": 10,
                    "Aggression": 7, "Reactions": 6, "Short Passing": 5,
                    "Ball Control": 4, "Jumping": 3},
    "full back": {"Sliding Tackle": 13, "Interceptions": 12, "Standing Tackle": 12,
                  "Crossing": 9, "Def Awareness": 9, "Reactions": 8, "Stamina": 8,
                  "Sprint Speed": 7, "Ball Control": 8, "Short Passing": 7,
                  "Acceleration": 5},
    "goalkeeper": {"GK Diving": 21, "GK Handling": 21, "GK Positioning": 21,
                   "GK Reflexes": 21, "Reactions": 11, "GK Kicking": 5},
}


def prior(position, stats):
    w = np.array([TEMPLATES[position].get(s, 0) for s in stats], dtype=float)
    return w / w.sum()


def positions_of(X, stats):
    names = list(TEMPLATES)[:-1]
    fit = np.column_stack([X @ prior(p, stats) for p in names])
    col = {s: X[:, k] for k, s in enumerate(stats)}
    keeper = ((col["Finishing"] < 35) & (col["Standing Tackle"] < 35)
              & (col["Dribbling"] < 40))
    return np.array(["goalkeeper" if k else names[int(np.argmax(row))]
                     for k, row in zip(keeper, fit)])


def choose_and_buy(X, stats, position):
    """Buy the youngsters, then in turns the most similar players of their position."""
    known = {}

    def buy(i):
        try:
            known[i] = float(label(i)["OVR+"])
            return True
        except BudgetSpent:
            return False

    for i in YOUNGSTERS:
        if not buy(i):
            return known

    queues = []
    for i in YOUNGSTERS:
        cols = prior(position[i], stats) > 0
        dist = np.sqrt(((X[:, cols] - X[i, cols]) ** 2).mean(axis=1))
        dist[position != position[i]] = np.inf
        queues.append([int(j) for j in np.argsort(dist) if np.isfinite(dist[j])])

    while len(known) < BUDGET and any(queues):
        for queue in queues:
            while queue and queue[0] in known:
                queue.pop(0)
            if queue and len(known) < BUDGET:
                if not buy(queue.pop(0)):
                    return known
    return known


def fit(X, y, weight, w0, strength):
    """Non-negative stat weights, pulled towards the starting weights w0."""
    total = weight.sum()
    if total <= 0:
        return w0, 0.0
    x_mean, y_mean = weight @ X / total, weight @ y / total
    root = np.sqrt(weight)
    A = np.vstack([(X - x_mean) * root[:, None], np.sqrt(strength) * np.eye(len(w0))])
    b = np.concatenate([(y - y_mean) * root, np.sqrt(strength) * w0])
    w = LinearRegression(positive=True, fit_intercept=False).fit(A, b).coef_
    return w, float(y_mean - x_mean @ w)


def main():
    header, body = read(DATA)
    stats = [n for n in header if not n.endswith(("+", "-")) and n not in SKIP]
    X = matrix(header, body, stats)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    position = positions_of(X, stats)
    rng = np.random.default_rng(SEED)

    known = choose_and_buy(X, stats, position)
    ids = np.array(list(known), dtype=int)
    y = np.array([known[int(i)] for i in ids])

    # A keeper is judged on keeping and basic skills; outfield players never on keeping.
    keeper_stats = set(GK) | {"Reactions", "Composure", "Short Passing", "Long Passing"}

    def allowed(p):
        return np.array([s in keeper_stats if p == "goalkeeper" else s not in GK
                         for s in stats])

    def weights_for(p):
        same = position[ids] == p
        other = (position[ids] != "goalkeeper") & (p != "goalkeeper")
        return np.where(same, 1.0, np.where(other, OTHER_WEIGHT, 0.0))

    # Pick how much to trust the starting knowledge by leaving one label out at a time.
    errors = {}
    for strength in STRENGTHS:
        miss = []
        for k, i in enumerate(ids):
            p = position[i]
            cols = allowed(p)
            weight = weights_for(p)
            weight[k] = 0
            if weight.sum() < 2:
                continue
            w, base = fit(X[ids][:, cols], y, weight, prior(p, stats)[cols], strength)
            miss.append(abs(base + X[i, cols] @ w - y[k]))
        errors[strength] = float(np.mean(miss)) if miss else np.inf
    strength = min(errors, key=errors.get) if len(ids) else STRENGTHS[-1]

    print(f"Labelled {len(ids)} players (oracle count: {spent()}).")
    if np.isfinite(errors[strength]):
        print(f"Typical error guessing a left-out rating: {errors[strength]:.1f} points.")
    else:
        print("Too few labels to learn from: advice rests on football knowledge alone.")
    print(f"\nWhich one stat to work on (gain from +{STEP} points in that stat alone):")
    print(f"{'row':>4} {'position':<19} {'work on':<17} {'now':>4} {'gain':>5} "
          f"{'agrees':>7}  next best")

    advice = {}
    for i in YOUNGSTERS:
        p = position[i]
        cols = np.where(allowed(p))[0]
        w0 = prior(p, stats)[cols]
        A = X[ids][:, cols]
        weight = weights_for(p)
        room = np.clip(99 - X[i, cols], 0, STEP)
        gain = fit(A, y, weight, w0, strength)[0] * room
        order = np.argsort(-gain, kind="stable")
        best, second = order[0], order[1]

        wins = 0
        for _ in range(BOOT if len(ids) else 0):
            count = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
            w = fit(A, y, weight * count, w0, strength)[0]
            wins += int(np.argmax(w * room) == best)

        name = stats[cols[best]]
        advice[str(i)] = name
        print(f"{i:>4} {p:<19} {name:<17} {X[i, cols[best]]:>4.0f} {gain[best]:>+5.1f} "
              f"{wins / BOOT:>7.0%}  {stats[cols[second]]} ({gain[second]:+.1f})")

    print("\n'agrees' is how often the same stat won when the labels were resampled.")
    print("Where gain and next best are close, either stat is a reasonable choice.")
    print("Positions are inferred from the stats, and the starting stat weights are an "
          "assumption that 50 labels can only partly test.")
    print("A gain assumes the other stats stay put. It does not say how hard a stat is "
          "to train (Reactions, for one, may be hard).")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
