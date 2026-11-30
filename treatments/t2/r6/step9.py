"""Step 9: spot players whose free stats look like data entry errors (no labels needed)."""
import json
from statistics import mean, pstdev

import step2
from step1 import DATA, load, ridge

SUSPECTS = "../../../data/suspect_reports.csv"
FLOOR = 0.15  # smallest typical miss, so near-exact stats do not exaggerate tiny gaps


def main():
    names = load()[0]
    step2.NEW = SUSPECTS  # replaces step 2's file of new players
    old, new = step2.features()
    records, reports = step2.read(DATA), step2.read(SUSPECTS)
    rows = old + new
    keeper = [x[-1] != 0 for x in rows]
    n = len(old)
    # For every report and training player: (surprise, stat, entered, expected).
    worst = [(0.0, "", 0.0, 0.0)] * len(rows)

    for j, name in enumerate(names):
        values = [float(r[name]) for r in records + reports]
        centre, sd = mean(values), pstdev(values) or 1.0
        top = 5 if max(values[:n]) <= 5 else 99
        # Hide the stat itself, including its goalkeeper copy, from the model.
        hidden = {j}
        if name.startswith("GK "):
            gk = [k for k, other in enumerate(names) if other.startswith("GK ")]
            hidden.add(len(names) + gk.index(j))
        A = [[v for k, v in enumerate(x) if k not in hidden] for x in rows]
        model = ridge(A[:n], [x[j] for x in old], penalty=1.0)
        guesses = [model(a) for a in A]
        miss = [x[j] - g for x, g in zip(rows, guesses)]
        typical = {}
        for kind in (False, True):
            group = [miss[i] ** 2 for i in range(n) if keeper[i] == kind]
            typical[kind] = max(FLOOR, mean(group) ** 0.5) if group else 1.0
        for i, value in enumerate(values):
            surprise = abs(miss[i]) / typical[keeper[i]]
            if not 1 <= value <= top:  # impossible values come first
                surprise += 100
            if surprise > worst[i][0]:
                worst[i] = (surprise, name, value, centre + guesses[i] * sd)

    # The bar: more surprising than 99% of the players already in scout1000.
    bar = sorted(w[0] for w in worst[:n])[int(0.99 * n)]
    found = worst[n:]
    order = sorted(range(len(found)), key=lambda i: found[i][0], reverse=True)
    suspects = [i for i in order if found[i][0] > bar][:10] or order[:1]

    print(f"Checked {len(found)} reports against the patterns in {n} players (no labels bought).")
    print(f"Surprise = how many typical misses a stat is from its expected value; bar {bar:.1f}.")
    print("(Impossible values get 100 extra.)")
    print(f"{'row':>3}  {'surprise':>8}  {'most doubtful stat':<20} {'entered':>7} {'expected':>8}")
    for i in suspects:
        surprise, name, value, expected = found[i]
        print(f"{i:>3}  {surprise:>8.1f}  {name:<20} {value:>7.0f} {expected:>8.0f}")
    top_row = suspects[0]
    print(f"Spotted: row {top_row} is the most suspicious, check its {found[top_row][1]}.")
    if found[top_row][0] <= bar:
        print("However, it is within the normal range, so there is no clear error.")
    print("These are unusual values, not proven errors: confirm them against the source.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
