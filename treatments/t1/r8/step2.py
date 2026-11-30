"""Step 2: "Guess a player's overall rating from his stats".

1. Describe each player by how well his stats fit each playing role. The role
   weights are hand-set approximations of football-game rating formulas.
2. Buy at most 50 ratings, for players who are typical of different player types.
3. Fit a ridge regression, choosing its strength by leave-one-out error.
4. Guess OVR+ for every player in guess_reports.csv.
"""
import csv
import json
import random

from oracle import label, BudgetSpent

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"
BUDGET = 50

# Role weights, written as "column:weight".
ROLES = {
    "ST": "Finishing:18,Positioning:13,Heading Accuracy:10,Shot Power:10,Reactions:8,"
          "Ball Control:10,Dribbling:7,Long Shots:3,Volleys:2,Short Passing:5,"
          "Acceleration:4,Sprint Speed:5,Strength:5",
    "WING": "Finishing:10,Dribbling:16,Ball Control:14,Crossing:9,Short Passing:9,"
            "Positioning:9,Reactions:7,Acceleration:7,Sprint Speed:6,Vision:6,"
            "Long Shots:4,Agility:3",
    "CAM": "Ball Control:15,Dribbling:13,Short Passing:16,Vision:14,Positioning:9,"
           "Reactions:7,Finishing:7,Long Shots:5,Long Passing:4,Acceleration:4,"
           "Sprint Speed:3,Agility:3",
    "CM": "Short Passing:17,Long Passing:13,Vision:13,Ball Control:14,Reactions:8,"
          "Dribbling:7,Interceptions:5,Positioning:6,Standing Tackle:5,"
          "Long Shots:4,Stamina:6",
    "CDM": "Short Passing:14,Interceptions:14,Standing Tackle:12,Def Awareness:9,"
           "Long Passing:10,Ball Control:10,Reactions:7,Aggression:5,"
           "Sliding Tackle:5,Stamina:6,Strength:4,Vision:4",
    "CB": "Def Awareness:14,Standing Tackle:17,Sliding Tackle:10,Heading Accuracy:10,"
          "Strength:10,Interceptions:13,Aggression:7,Short Passing:5,Reactions:5,"
          "Ball Control:4,Jumping:3,Sprint Speed:2",
    "FB": "Sliding Tackle:14,Standing Tackle:11,Interceptions:12,Def Awareness:8,"
          "Crossing:9,Stamina:8,Reactions:8,Sprint Speed:7,Acceleration:5,"
          "Ball Control:7,Short Passing:7,Heading Accuracy:4",
    "GK": "GK Diving:21,GK Handling:21,GK Kicking:5,GK Reflexes:21,"
          "GK Positioning:21,Reactions:11",
}
WEIGHTS = {role: {k: float(v) for k, v in (p.split(":") for p in text.split(","))}
           for role, text in ROLES.items()}
EXTRA = ["Reactions", "Composure", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY",
         "Strength", "Stamina", "Weak foot", "Skill moves"]


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = []
        for row in csv.DictReader(f):
            clean = {}
            for key, value in row.items():
                name = key.strip()
                if name.endswith(("+", "-")):
                    continue  # goals are never used as inputs
                try:
                    clean[name] = float(value)
                except (TypeError, ValueError):
                    pass
            rows.append(clean)
    return rows


def fill(rows, means):
    return [{k: r.get(k, m) for k, m in means.items()} for r in rows]


def describe(r):
    """Feature vector: best role fit first, then smaller correction terms."""
    fit = {role: sum(r.get(k, 50.0) * v for k, v in w.items()) / sum(w.values())
           for role, w in WEIGHTS.items()}
    keeper = all(abs(r.get(a, 0) - r.get(b, 100)) < 0.01 for a, b in
                 (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking")))
    if keeper:
        role = "GK"
    else:
        role = max((x for x in fit if x != "GK"), key=fit.get)
    best = fit[role]
    x = [(best - 65) / 10, ((best - 65) / 10) ** 2]
    x += [1.0 if role == name else 0.0 for name in ROLES]
    for name in EXTRA:
        scale = 1.0 if name in ("Weak foot", "Skill moves") else 10.0
        centre = 3.0 if scale == 1.0 else 65.0
        # A keeper's face stats mean something else, so leave them out for him.
        unused = keeper and name not in ("Reactions", "Composure")
        x.append(0.0 if unused else (r.get(name, centre) - centre) / scale)
    return x


def distance(a, b):
    # Role fit matters most when deciding whether two players are alike.
    weights = [3.0, 0.3] + [1.0] * len(ROLES) + [0.3] * len(EXTRA)
    return sum(w * (p - q) ** 2 for w, p, q in zip(weights, a, b))


def choose(pool, targets, n):
    """k-medoids: n pool players who best represent the pool and the new players."""
    everyone = pool + targets
    rng = random.Random(2)
    centres = [rng.randrange(len(pool))]
    near = [distance(x, pool[centres[0]]) for x in pool]
    while len(centres) < min(n, len(pool)):
        free = [i for i in range(len(pool)) if i not in centres]
        w = [near[i] + 1e-9 for i in free]
        i = rng.choices(free, weights=w)[0]
        centres.append(i)
        near = [min(d, distance(x, pool[i])) for d, x in zip(near, pool)]
    for _ in range(6):
        groups = [[] for _ in centres]
        for x in everyone:
            g = min(range(len(centres)), key=lambda c: distance(x, pool[centres[c]]))
            groups[g].append(x)
        updated = []
        for old, group in zip(centres, groups):
            if not group:
                updated.append(old)
                continue
            mean = [sum(col) / len(group) for col in zip(*group)]
            free = (i for i in range(len(pool)) if i not in updated)
            updated.append(min(free, key=lambda i: distance(pool[i], mean)))
        if updated == centres:
            break
        centres = updated
    return list(dict.fromkeys(centres))


def solve(A, b):
    n = len(b)
    M = [row[:] + [v] for row, v in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        out[r] = (M[r][n] - sum(M[r][k] * out[k] for k in range(r + 1, n))) / M[r][r]
    return out


def fit(X, y, penalty):
    """Ridge with a free intercept and a barely penalised best-role-fit term."""
    Z = [[1.0] + x for x in X]
    width = len(Z[0])
    pen = [1e-8, 0.01] + [penalty] * (width - 2)
    cols = list(zip(*Z))
    A = [[sum(p * q for p, q in zip(cols[j], cols[k])) + (pen[j] if j == k else 0.0)
          for k in range(width)] for j in range(width)]
    b = [sum(p * q for p, q in zip(cols[j], y)) for j in range(width)]
    return solve(A, b)


def predict(w, x):
    return w[0] + sum(a * b for a, b in zip(w[1:], x))


def loo_error(X, y, penalty):
    total = 0.0
    for i in range(len(y)):
        w = fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:], penalty)
        total += abs(predict(w, X[i]) - y[i])
    return total / len(y)


def main():
    old, new = read(DATA), read(NEW)
    names = sorted({k for r in old for k in r})
    means = {}
    for k in names:
        values = [r[k] for r in old if k in r]
        means[k] = sum(values) / len(values)
    pool = [describe(r) for r in fill(old, means)]
    targets = [describe(r) for r in fill(new, means)]

    X, y = [], []
    for i in choose(pool, targets, BUDGET):
        try:
            value = label(i)["OVR+"]
        except BudgetSpent:
            break
        X.append(pool[i])
        y.append(float(value))
    if len(y) < 3:
        raise SystemExit("Too few labels available to fit a model.")

    errors = {p: loo_error(X, y, p) for p in (0.1, 0.3, 1.0, 3.0, 10.0)}
    penalty = min(errors, key=errors.get)
    w = fit(X, y, penalty)
    guesses = [round(min(99.0, max(1.0, predict(w, x))), 1) for x in targets]

    print(f"Bought {len(y)} ratings from the 1,000-player file.")
    print(f"Leave-one-out mean absolute error on those: {errors[penalty]:.2f} points")
    print("(an estimate only; the new players' true ratings are unknown).\n")
    print(f"{'new row':>7} {'guessed OVR':>12}")
    for i, g in enumerate(guesses):
        print(f"{i:>7} {g:>12.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
