"""Step 4: as scouting reports arrive one at a time, say who is worth a closer look."""
import csv
import json
import os
import tempfile

import step2
from oracle import label, spent
from step1 import DATA, GOALS, ridge, scorer

STREAM = "../../../data/stream_reports.csv"
SHARE = 0.10  # the bar: as promising as the top 10% of the players in scout1000


def features(path, reports):
    """step2.features for scout1000 plus only the given reports (written to path)."""
    with open(DATA, newline="") as f:
        header = next(csv.reader(f))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(reports)
    step2.NEW = path  # replaces step 2's file of new players
    return step2.features()


def fit(X, known):
    """Return a function giving a player's guessed OVR+, Age- from free columns."""
    models = {g: ridge([X[i] for i in known], [known[i][g] for i in known])
              for g in GOALS}
    return lambda x: {g: models[g](x) for g in GOALS}


def main():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "report.csv")
        X, _ = features(path, [])
        known = {i: label(i) for i in step2.representatives(X)}
        score = scorer(known)
        guess = fit(X, known)
        ranked = sorted((score(guess(x)) for x in X), reverse=True)
        bar = ranked[int(SHARE * len(ranked)) - 1]
        print(f"Labelled {spent()} players from scout1000.")
        print(f"A report is flagged if its guessed score is at least {bar:.2f} "
              f"(top {SHARE:.0%} of scout1000). Score = high OVR and young age.")
        print("These are guesses from the free stats, so check flagged players in person.")
        print("row  guessed OVR  guessed age  score  decision")

        flagged = []
        with open(STREAM, newline="") as f:
            for row, report in enumerate(csv.DictReader(f)):
                # Only this report joins scout1000: later reports are never read early.
                X, (x,) = features(path, [report])
                v = fit(X, known)(x)
                s = score(v)
                if s >= bar:
                    flagged.append(row)
                print(f"{row:>3}  {v['OVR+']:>11.1f}  {v['Age-']:>11.1f}  {s:>5.2f}  "
                      f"{'CLOSER LOOK' if s >= bar else 'pass'}", flush=True)

    print(f"Flagged {len(flagged)} reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
