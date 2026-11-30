"""Step 5: why are the low-rated players low-rated? (outfield players, at most 50 labels)"""
import json

from oracle import label, spent
from step1 import DATA, load, ridge
from step2 import features, read, representatives

LOW = 0.25  # "low-rated": the bottom quarter by guessed OVR


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def main():
    names = load()[0]
    # Detailed skills only: headline columns (PAC, SHO, ...) merely summarize them.
    columns = range(names.index("Acceleration"), names.index("Weak foot"))
    # Goalkeepers are rated on other skills, so they would distort the blame.
    full = features()[0]
    outfield = [i for i, x in enumerate(full) if x[-1] == 0]
    X = [[full[i][j] for j in columns] for i in outfield]

    chosen = representatives(X)
    model = ridge([X[i] for i in chosen],
                  [label(outfield[i])["OVR+"] for i in chosen])

    guesses = [model(x) for x in X]
    order = sorted(range(len(X)), key=guesses.__getitem__)
    low = order[:int(LOW * len(order))]
    gap = mean(guesses[i] for i in low) - mean(guesses)

    zero = [0.0] * len(columns)
    records = read(DATA)
    blame = []
    for k, j in enumerate(columns):
        unit = zero[:]
        unit[k] = 1.0
        weight = model(unit) - model(zero)
        points = weight * (mean(X[i][k] for i in low) - mean(x[k] for x in X))
        raw_low = mean(float(records[outfield[i]][names[j]]) for i in low)
        raw_all = mean(float(records[i][names[j]]) for i in outfield)
        blame.append((points, names[j], raw_low, raw_all))
    blame.sort()

    print(f"Labelled {spent()} outfield players (goalkeepers excluded).")
    print(f"The bottom {LOW:.0%} by guessed OVR are {-gap:.1f} points below "
          "the average outfield player.")
    print("Stats that account for the most of that shortfall:")
    print(f"{'stat':<20} {'OVR points':>10} {'low group':>10} {'all outfield':>13}")
    for points, name, raw_low, raw_all in blame[:8]:
        print(f"{name:<20} {points:>10.2f} {raw_low:>10.1f} {raw_all:>13.1f}")
    print("These are estimates from a model of OVR. Related stats share the blame, "
          "and this does not prove that training them would raise a rating.")
    print(json.dumps({"stats": [name for _, name, _, _ in blame[:3]]}))


if __name__ == "__main__":
    main()
