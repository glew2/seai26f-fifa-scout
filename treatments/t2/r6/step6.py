"""Step 6: a hand-applicable rule of thumb for spotting a future star."""
import json

from oracle import label, spent
from step1 import scorer
from step2 import features, read, representatives, DATA
from step4 import SHARE, fit


def count(mask):
    return bin(mask).count("1")


def main():
    X = features()[0]
    records = read(DATA)
    known = {i: label(i) for i in representatives(X)}
    score = scorer(known)
    guess = fit(X, known)
    # A "star" is in the top 10% for high OVR and youth (true labels where bought).
    scores = [score(known[i] if i in known else guess(x)) for i, x in enumerate(X)]
    bar = sorted(scores, reverse=True)[int(SHARE * len(X)) - 1]
    stars = sum(1 << i for i, s in enumerate(scores) if s >= bar)

    conditions = []
    for name in records[0]:
        if name.endswith(("+", "-")):
            continue
        values = [float(r[name]) for r in records]
        ordered = sorted(values)
        for t in sorted({round(ordered[len(values) * q // 20]) for q in range(1, 20)}):
            for op in (">=", "<="):
                mask = sum(1 << i for i, v in enumerate(values)
                           if (v >= t if op == ">=" else v <= t))
                conditions.append(((name, op, t), mask))

    def f1(mask):
        """Balance between catching stars and not raising false alarms."""
        return 2 * count(mask & stars) / (count(mask) + count(stars))

    # Beam search: extend the 40 best rules by one condition, up to 3 conditions.
    beam = [((), (1 << len(X)) - 1)]
    best_value, rule, matched = 0.0, (), 0
    for _ in range(3):
        grown = {}
        for parts, mask in beam:
            for part, m in conditions:
                if part not in parts:
                    grown[tuple(sorted(parts + (part,)))] = mask & m
        beam = sorted(grown.items(), key=lambda item: f1(item[1]), reverse=True)[:40]
        # A longer rule must be clearly better to be worth remembering.
        if f1(beam[0][1]) > best_value + 0.01:
            rule, matched = beam[0]
            best_value = f1(matched)

    print(f"Labelled {spent()} players.")
    print("Rule of thumb: take a closer look if ALL of these hold:")
    for name, op, t in rule:
        print(f"  {name} {op} {t}")
    hits = count(matched & stars)
    print(f"\nAcross {len(X)} players the rule selects {count(matched)}. "
          f"{hits} of them are stars ({hits / count(matched):.0%}, "
          f"against {count(stars) / len(X):.0%} of all players).")
    print(f"It catches {hits} of {count(stars)} stars ({hits / count(stars):.0%}).")
    print("Most star statuses above are model estimates, not true labels.")

    print("\nTrue labels of the players bought:")
    print("group          players  average OVR  average age  stars")
    for title, group in (("rule matches", [i for i in known if matched >> i & 1]),
                         ("all labelled", list(known))):
        if group:
            ovr = sum(known[i]["OVR+"] for i in group) / len(group)
            age = sum(known[i]["Age-"] for i in group) / len(group)
            print(f"{title:<14} {len(group):>7}  {ovr:>11.1f}  {age:>11.1f}  "
                  f"{sum(scores[i] >= bar for i in group):>5}")
        else:
            print(f"{title:<14}       0  (no direct check possible)")
    print("The same labels helped build the rule, so this check is optimistic. "
          "Use it to shortlist players, not to judge them.")
    print(json.dumps({"rule": [list(part) for part in rule]}))


if __name__ == "__main__":
    main()
