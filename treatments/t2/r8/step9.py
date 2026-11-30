"""Step 9: spot new reports whose stats look like data entry errors."""
import csv
import json
import math
import statistics

import step1
import step2
import step3

NEW = "../../../data/suspect_reports.csv"
RIDGE = 1.0
NORMAL = 0.99  # unusual: stranger than 99% of the players in scout1000


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def is_keeper(r, names):
    """Use the median GK stat, so that one mistyped value cannot change the group."""
    return statistics.median(number(r[n]) for n in names if n.startswith("GK ")) > 35


def fit(rows, names):
    """Learn to predict every stat from all the others (ridge regression)."""
    cols = [[float(r[n]) for r in rows] for n in names]
    mean = [statistics.mean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1 for c in cols]
    Z = [[(x - m) / s for x in c] for c, m, s in zip(cols, mean, sd)]
    G = [[sum(a * b for a, b in zip(p, q)) for q in Z] for p in Z]
    weights = []
    for k in range(len(names)):
        others = [j for j in range(len(names)) if j != k]
        A = [[G[i][j] + (RIDGE if i == j else 0) for j in others] for i in others]
        weights.append(dict(zip(others, step2.solve(A, [G[k][j] for j in others]))))

    def expected(r):
        z = [(number(r[n]) - m) / s for n, m, s in zip(names, mean, sd)]
        z = [0 if math.isnan(v) else v for v in z]
        return [mean[k] + sd[k] * sum(w * z[j] for j, w in weights[k].items())
                for k in range(len(names))]

    # The usual size of a miss for each stat (at least 1 point).
    misses = [[float(r[n]) - e for n, e in zip(names, expected(r))] for r in rows]
    usual = [max(1, math.sqrt(statistics.mean(m * m for m in col)))
             for col in zip(*misses)]
    return expected, usual


def strangest(r, names, model):
    """Return (score, stat, value, expected value) for the most surprising stat."""
    expected, usual = model
    found = []
    for n, e, u in zip(names, expected(r), usual):
        x = number(r[n])
        top = 5 if n in ("Weak foot", "Skill moves") else 99
        score = abs(x - e) / u
        if not (1 <= x <= top and x == int(x)):
            # Blank or impossible values come first; fractional headline-free
            # values are impossible too.
            score = 1000 + (0 if math.isnan(score) else score)
        found.append((score, n, r[n], e))
    return max(found)


def main():
    rows, _ = step1.load()
    names = [n for n in rows[0] if n[-1] not in "+-"]
    # A column may only be required to hold whole numbers if the clean data does.
    whole = all(float(r[n]).is_integer() for r in rows for n in names)
    with open(NEW, newline="", encoding="utf-8-sig") as f:
        new = list(csv.DictReader(f))

    models, usual_scores = {}, []
    for keeper in (False, True):
        group = [r for r in rows if step3.is_keeper(r) == keeper]
        models[keeper] = fit(group, names)
        usual_scores += [strangest(r, names, models[keeper]) for r in group]
    ordered = sorted(s[0] for s in usual_scores if whole or s[0] < 1000)
    bar = ordered[int(NORMAL * len(ordered)) - 1]

    results = [strangest(r, names, models[is_keeper(r, names)]) for r in new]
    ranked = sorted(range(len(new)), key=lambda i: results[i][0], reverse=True)
    suspects = [i for i in ranked if results[i][0] > bar][:10]

    print(f"Checked {len(new)} reports against the patterns in {len(rows)} players "
          "(no labels bought).")
    print(f"A report is suspect if a stat misses its expected value by more than "
          f"{bar:.1f} times the usual miss.\n")
    print("row  stat                 entered  expected  strangeness")
    for i in suspects:
        score, name, value, e = results[i]
        note = "impossible value" if score >= 1000 else f"{score:.1f}"
        print(f"{i:3}  {name:20} {value:>7} {e:9.1f}  {note}")
    print("\nThese are suspicions, not proof: an unusual player can look like a typo. "
          "Check them against the original reports.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
