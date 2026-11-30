import json
from statistics import mean, pstdev

from step1 import GOALS, load, ridge

NEW = "../../../data/suspect_reports.csv"
STARS = ("Weak foot", "Skill moves")  # rated 1 to 5, all other columns 1 to 99
PAIRS = (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking"))


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0  # blank or unreadable: caught below as an impossible value


def is_keeper(r):
    # Two matches out of three, so one mistyped value does not hide a goalkeeper.
    return sum(number(r[a]) == number(r[b]) for a, b in PAIRS) >= 2


def main():
    ref, new = load(), load(NEW)
    found, normal = {}, []  # worst (score, column, value, expected) per new row; reference scores

    for kind in (False, True):
        train = [r for r in ref if is_keeper(r) == kind]
        ids = [i for i, r in enumerate(new) if is_keeper(r) == kind]
        # Outfield players' GK columns say little about them, so only range-check those.
        names = [n for n in ref[0] if n not in GOALS and (kind or not n.startswith("GK "))]
        table = train + [new[i] for i in ids]
        cols = [[number(r[n]) for r in table] for n in names]
        scaled = []
        for c in cols:
            m, s = mean(c[:len(train)]), pstdev(c[:len(train)]) or 1
            scaled.append([(v - m) / s for v in c])

        worst = [(0, "", 0, 0)] * len(table)
        for j, name in enumerate(names):
            # Predict this column from all the others, learned from scout1000 only.
            X = [list(x) for x in zip(*(scaled[:j] + scaled[j + 1:]))]
            y = cols[j]
            model = ridge(X[:len(train)], y[:len(train)])
            guess = [model(x) for x in X]
            rms = mean((v - g) ** 2 for v, g in zip(y[:len(train)], guess)) ** 0.5
            # Widen the usual miss when there are few players per column (keepers).
            spread = max(rms, 1) / max(1 - len(X[0]) / len(train), 0.3)
            worst = [max(w, (abs(v - g) / spread, name, v, g), key=lambda t: t[0])
                     for w, v, g in zip(worst, y, guess)]

        normal += [w[0] for w in worst[:len(train)]]
        found.update(zip(ids, worst[len(train):]))

    impossible = {}
    for i, r in enumerate(new):
        for n in ref[0]:
            if n not in GOALS and not 1 <= number(r[n]) <= (5 if n in STARS else 99):
                impossible.setdefault(i, []).append(f"{n} = '{r[n]}'")

    # The bar: only 1 in 100 scout1000 players looks stranger than this.
    bar = sorted(normal)[int(0.99 * len(normal))]
    ranked = sorted(found, key=lambda i: (len(impossible.get(i, ())), found[i][0]), reverse=True)
    suspects = [i for i in ranked if i in impossible or found[i][0] > bar][:10] or ranked[:1]

    print(f"Possible data entry errors among {len(new)} new reports (most suspicious first)")
    for i in suspects:
        z, name, value, expected = found[i]
        if i in impossible:
            print(f"  row {i:3d}: impossible value: {', '.join(impossible[i])}")
        else:
            print(f"  row {i:3d}: {name} is {value:.0f}, other stats suggest about {expected:.0f}"
                  f" ({z:.1f} times the usual miss)")
    print(f"Unusualness bar: {bar:.1f} times the usual miss. No labels were needed.")
    print("These are suspects to check against the source, not confirmed errors.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
