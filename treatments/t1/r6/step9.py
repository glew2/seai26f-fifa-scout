"""Step 9: spot players whose stats look like a data entry error.

A report is suspicious when:
1. a value is impossible (missing, not a number, out of range, or a fraction
   where whole numbers are expected), or
2. a value strongly disagrees with the player's other stats. For every column,
   a ridge model learned from the scouting file predicts it from the others.
   The summary columns (PAC, SHO, ...) are predicted from the detailed stats.

Goalkeepers and outfield players are modelled separately. The typical miss of
each model is measured by cross-validation. No labels are needed or bought.
"""
import csv
import json
import math

from step1 import solve
from step2 import TRAIN

SUSPECTS = "../../../data/suspect_reports.csv"
SUMMARIES = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
SMALL_SCALE = ("Weak foot", "Skill moves")
FOLDS = 5
MIN_THRESHOLD = 4.5
IMPOSSIBLE = 1000.0


def parse(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = [n for n in reader.fieldnames if not n.endswith(("+", "-"))]
        return names, list(reader)


def whole(value):
    return abs(value - round(value)) < 1e-6


def is_keeper(player):
    """Keepers have whole, fairly high GK values; outfield ones are fractions."""
    gk = [v for n, v in player.items() if n.startswith("GK ") and v is not None]
    if not gk:
        return False
    middle = sorted(gk)[len(gk) // 2]
    return sum(whole(v) for v in gk) >= 3 and middle > 30


def impossible(player, keeper):
    problems = []
    for name, value in player.items():
        if value is None:
            problems.append((IMPOSSIBLE, name, "missing or not a number"))
            continue
        low, high = (1, 5) if name in SMALL_SCALE else (1, 99)
        if not low <= value <= high:
            problems.append((IMPOSSIBLE + abs(value), name,
                             f"{value:g} is outside {low}-{high}"))
        elif not whole(value) and (keeper or not name.startswith("GK ")):
            problems.append((IMPOSSIBLE, name,
                             f"{value:g} should be a whole number"))
    return problems


def fit_all(rows, names, penalty):
    """Fit one ridge model per column; return a list of predictor functions."""
    d = len(names)
    means = [sum(col) / len(rows) for col in zip(*rows)]
    cols = [[v - m for v in col] for col, m in zip(zip(*rows), means)]
    gram = [[0.0] * d for _ in range(d)]
    for j in range(d):
        for k in range(j, d):
            gram[j][k] = gram[k][j] = sum(a * b for a, b in zip(cols[j], cols[k]))

    models = []
    for target, name in enumerate(names):
        summary = name in SUMMARIES
        use = [j for j in range(d)
               if j != target and not (summary and names[j] in SUMMARIES)]
        pen = 1.0 if summary else penalty
        A = [[gram[j][k] + (pen if j == k else 0.0) for k in use] for j in use]
        w = solve(A, [gram[j][target] for j in use])

        def model(x, target=target, use=use, w=w):
            return means[target] + sum(a * (x[j] - means[j])
                                       for a, j in zip(w, use))

        models.append(model)
    return models, means


def train(rows, names, penalty):
    """Return (models, column means, typical misses, training scores)."""
    errors = [[0.0] * len(names) for _ in rows]
    for fold in range(FOLDS):
        kept = [r for i, r in enumerate(rows) if i % FOLDS != fold]
        models, _ = fit_all(kept, names, penalty)
        for i in range(fold, len(rows), FOLDS):
            errors[i] = [rows[i][j] - m(rows[i]) for j, m in enumerate(models)]
    scales = []
    for j, name in enumerate(names):
        floor = 0.4 if name in SMALL_SCALE else 1.0
        rmse = math.sqrt(sum(e[j] ** 2 for e in errors) / len(errors))
        scales.append(max(floor, rmse))
    scores = [max(abs(v) / s for v, s in zip(e, scales)) for e in errors]
    models, means = fit_all(rows, names, penalty)
    return models, means, scales, scores


def main():
    names, raw_train = load(TRAIN)
    _, raw_new = load(SUSPECTS)

    groups = {False: [], True: []}
    for r in raw_train:
        player = {n: parse(r[n]) for n in names}
        if all(v is not None for v in player.values()):
            groups[is_keeper(player)].append([player[n] for n in names])

    trained = {}
    for keeper, rows in groups.items():
        if len(rows) >= 2 * FOLDS:
            trained[keeper] = train(rows, names, 100.0 if keeper else 30.0)

    # Unusual but genuine players exist, so set the bar from the scouting file.
    train_scores = sorted(s for t in trained.values() for s in t[3])
    threshold = max(MIN_THRESHOLD,
                    train_scores[int(0.99 * (len(train_scores) - 1))])

    results = []
    for row, r in enumerate(raw_new):
        player = {n: parse(r.get(n)) for n in names}
        keeper = is_keeper(player)
        if keeper not in trained:
            keeper_model = not keeper
        else:
            keeper_model = keeper
        models, means, scales, _ = trained[keeper_model]
        problems = impossible(player, keeper)
        bad = {name for _, name, _ in problems}

        # Impossible values are replaced so they do not distort other checks.
        x = [means[j] if n in bad else player[n] for j, n in enumerate(names)]
        for j, (name, model) in enumerate(zip(names, models)):
            if name in bad:
                continue
            expected = model(x)
            z = abs(x[j] - expected) / scales[j]
            problems.append((z, name, f"{x[j]:g}, but other stats suggest "
                                      f"about {expected:.0f}"))
        problems.sort(key=lambda p: -p[0])
        results.append((problems[0][0], row, keeper, problems))

    results.sort(key=lambda item: (-item[0], item[1]))
    flagged = [item for item in results if item[0] > threshold][:10]

    print(f"Checked {len(raw_new)} new reports against "
          f"{len(train_scores)} scouting-file players. No labels bought.")
    print(f"A report is flagged if a value is impossible, or misses what the "
          f"other stats suggest by more than {threshold:.1f} times the typical "
          f"miss.")
    if not flagged:
        print("No report stands out as a likely data entry error.")
    for rank, (score, row, keeper, problems) in enumerate(flagged, 1):
        kind = "goalkeeper" if keeper else "outfield"
        level = ("impossible value" if score >= IMPOSSIBLE
                 else f"{score:.1f} times the typical miss")
        print(f"\n{rank}. row {row} ({kind}): {level}")
        shown = [p for p in problems if p[0] > threshold][:3]
        for _, name, text in shown:
            print(f"     {name}: {text}")
    print()
    print("These are leads to verify against the original report. An unusual "
          "player can look like a typo, and small typos can go unnoticed. One "
          "wrong value can also make related columns look odd.")
    print(json.dumps({"suspects": [item[1] for item in flagged]}))


if __name__ == "__main__":
    main()
