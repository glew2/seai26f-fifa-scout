import csv
import json
from statistics import mean, pstdev

from oracle import spent
from step1 import GOALS, load, features, ridge, search

STREAM = "../../../data/stream_reports.csv"
SHARE = 0.10  # "worth a closer look" = predicted to be in the top 10% of the scout pool


def main():
    rows = load()
    X = features(rows)
    known, score = search(X)
    models = {g: ridge([X[i] for i in known], [known[i][g] for i in known]) for g in GOALS}

    def promise(x):
        return score({g: models[g](x) for g in GOALS})

    # The bar is fixed from scout1000 before the first report arrives.
    bar = sorted((promise(x) for x in X), reverse=True)[round(SHARE * len(X)) - 1]
    # Scale new reports exactly as features() scaled the scout pool.
    scale = []
    for name in rows[0]:
        if name not in GOALS:
            values = [float(r[name]) for r in rows]
            scale.append((name, mean(values), pstdev(values) or 1))

    print(f"Learned from {spent()} labels. Flagging reports with predicted score >= {bar:.2f}")
    print(f"(high rating for a low age; the bar is the top {SHARE:.0%} of the scout pool)")
    flagged = []
    with open(STREAM, newline="", encoding="utf-8-sig") as f:
        for i, report in enumerate(csv.DictReader(f)):
            x = [(float(report[name]) - m) / s for name, m, s in scale]
            value = promise(x)
            if value >= bar:
                flagged.append(i)
            verdict = "LOOK CLOSER" if value >= bar else "pass"
            print(f"  report {i:3d}: predicted OVR {models['OVR+'](x):.0f}, "
                  f"age {models['Age-'](x):.0f}, score {value:+.2f} -> {verdict}", flush=True)

    print(f"Flagged {len(flagged)} reports. These are estimates from free columns, not confirmed ratings.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
