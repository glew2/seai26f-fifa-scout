"""Step 2: guess a player's overall rating (OVR) from his stats.

1. For each player, score every position as a weighted mix of the relevant
   skills. The best of these scores is a rough, label-free guess of OVR.
2. Buy 50 labels spread evenly over positions and skill levels.
3. Fit a ridge model that calibrates the rough guess and corrects it with a few
   other stats. Its penalty is chosen by leave-one-out error.
4. Guess OVR for the new players.
"""
import csv
import json
import math

from oracle import label, spent, BudgetSpent

TRAIN = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"
BUDGET = 50
PENALTIES = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

# Approximate position weights (domain knowledge, normalised when used).
POSITIONS = {
    "striker": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10,
                "Shot Power": 10, "Ball Control": 10, "Reactions": 8,
                "Dribbling": 7, "Strength": 5, "Short Passing": 5,
                "Sprint Speed": 5, "Acceleration": 4, "Long Shots": 3,
                "Volleys": 2, "Penalties": 2},
    "winger": {"Dribbling": 16, "Ball Control": 14, "Finishing": 10,
               "Short Passing": 9, "Crossing": 9, "Positioning": 9,
               "Acceleration": 7, "Reactions": 7, "Sprint Speed": 6,
               "Vision": 6, "Long Shots": 4, "Agility": 3},
    "playmaker": {"Short Passing": 16, "Ball Control": 15, "Vision": 14,
                  "Dribbling": 13, "Positioning": 9, "Reactions": 7,
                  "Finishing": 7, "Long Shots": 5, "Acceleration": 4,
                  "Long Passing": 4, "Sprint Speed": 3, "Agility": 3},
    "midfielder": {"Short Passing": 17, "Ball Control": 14, "Long Passing": 13,
                   "Vision": 13, "Reactions": 8, "Dribbling": 7,
                   "Positioning": 6, "Stamina": 6, "Interceptions": 5,
                   "Standing Tackle": 5, "Long Shots": 4, "Finishing": 2},
    "holding": {"Short Passing": 14, "Interceptions": 14, "Standing Tackle": 12,
                "Long Passing": 10, "Ball Control": 10, "Def Awareness": 9,
                "Reactions": 7, "Stamina": 6, "Aggression": 5,
                "Sliding Tackle": 5, "Strength": 4, "Vision": 4},
    "centre_back": {"Standing Tackle": 17, "Def Awareness": 14,
                    "Interceptions": 13, "Sliding Tackle": 10,
                    "Heading Accuracy": 10, "Strength": 10, "Aggression": 7,
                    "Reactions": 5, "Short Passing": 5, "Ball Control": 4,
                    "Jumping": 3, "Sprint Speed": 2},
    "full_back": {"Sliding Tackle": 14, "Interceptions": 12,
                  "Standing Tackle": 11, "Crossing": 9, "Def Awareness": 8,
                  "Reactions": 8, "Stamina": 8, "Short Passing": 7,
                  "Ball Control": 7, "Sprint Speed": 7, "Acceleration": 5,
                  "Heading Accuracy": 4},
}
KEEPER = {"GK Diving": 21, "GK Handling": 21, "GK Positioning": 21,
          "GK Reflexes": 21, "Reactions": 11, "GK Kicking": 5}
GROUPS = list(POSITIONS) + ["keeper"]
EXTRAS = ["Reactions", "Composure", "Ball Control", "Short Passing", "PAC",
          "SHO", "PAS", "DRI", "DEF", "PHY", "Strength", "Skill moves",
          "Weak foot"]


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k: number(v) for k, v in r.items() if not k.endswith(("+", "-"))}
                for r in csv.DictReader(f)]


def mix(player, weights):
    return sum(player[k] * w for k, w in weights.items()) / sum(weights.values())


def profile(player):
    """Return (best position, rough rating) without using any label."""
    gk = [player[k] for k in KEEPER if k.startswith("GK ")]
    # Outfield players carry filled-in (fractional) goalkeeping values.
    whole = all(abs(v - round(v)) < 1e-6 for v in gk)
    if whole and sum(gk) / len(gk) > 40:
        return "keeper", mix(player, KEEPER)
    scores = {name: mix(player, w) for name, w in POSITIONS.items()}
    best = max(scores, key=scores.get)
    return best, scores[best]


def features(player):
    group, rough = profile(player)
    keeper = group == "keeper"
    row = [1.0, (rough - 65.0), (rough - 65.0) ** 2 / 20.0]
    row += [1.0 * (group == g) * 3.0 for g in GROUPS]
    for name in EXTRAS:
        scale = 1.0 if name in ("Skill moves", "Weak foot") else 10.0
        centre = 3.0 if scale == 1.0 else 60.0
        # Keepers' outfield stats mean something else, so keep only two.
        use = not keeper or name in ("Reactions", "Composure")
        row.append((player[name] - centre) / scale if use else 0.0)
    return row


def solve(a, b):
    n = len(b)
    m = [row + [v] for row, v in zip(a, b)]
    for c in range(n):
        pivot = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[pivot] = m[pivot], m[c]
        for r in range(c + 1, n):
            factor = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= factor * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def fit(X, y, penalty):
    """Ridge; the intercept and rough rating are left almost unpenalised."""
    d = len(X[0])
    pen = [1e-6, 1e-3] + [penalty] * (d - 2)
    # Shrink the rough rating's slope toward 1 rather than toward 0.
    target = [v - x[1] for x, v in zip(X, y)]
    A = [[sum(x[j] * x[k] for x in X) + (pen[j] if j == k else 0.0)
          for k in range(d)] for j in range(d)]
    b = [sum(x[j] * v for x, v in zip(X, target)) for j in range(d)]
    w = solve(A, b)
    w[1] += 1.0
    return w


def predict(w, x):
    return sum(a * b for a, b in zip(w, x))


def loo_error(X, y, penalty):
    errors = []
    for i in range(len(y)):
        w = fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:], penalty)
        errors.append(abs(predict(w, X[i]) - y[i]))
    return sum(errors) / len(errors)


def choose(players):
    """Evenly spaced picks from the players sorted by position, then level."""
    order = sorted(range(len(players)),
                   key=lambda i: (GROUPS.index(profile(players[i])[0]),
                                  profile(players[i])[1], i))
    count = min(BUDGET, len(order))
    return [order[int((k + 0.5) * len(order) / count)] for k in range(count)]


def main():
    players = load(TRAIN)
    new = load(NEW)

    ids, y = [], []
    for i in choose(players):
        try:
            y.append(label(i)["OVR+"])
            ids.append(i)
        except BudgetSpent:
            break
    if len(ids) < 2:
        raise SystemExit("Not enough labels available.")

    X = [features(players[i]) for i in ids]
    errors = {p: loo_error(X, y, p) for p in PENALTIES}
    penalty = min(errors, key=errors.get)
    w = fit(X, y, penalty)

    low, high = 40.0, 99.0
    guesses = [round(min(high, max(low, predict(w, features(p)))), 1) for p in new]

    print(f"Learned from {spent()} labelled players.")
    print(f"Typical miss (leave-one-out mean absolute error on those players): "
          f"{errors[penalty]:.2f} OVR points.")
    print("This is an estimate; the new players' true ratings are unknown.")
    print(f"First 15 of {len(new)} new players:")
    print(f"{'row':>4} {'looks like':>12} {'guessed OVR':>12}")
    for i, (p, g) in enumerate(zip(new[:15], guesses[:15])):
        print(f"{i:>4} {profile(p)[0]:>12} {g:>12.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
