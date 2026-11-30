"""Step 8: which one stat should each youngster work on to raise his rating the most?"""
import json
import math

import step1
import step3
import step4
from oracle import label, spent

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 10  # the same training gain, in stat points, is tried on every stat
HEADLINE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}  # summaries, not trained directly
STARS = {"Weak foot", "Skill moves"}  # 1-5 scales, so +10 points makes no sense


def main():
    rows, X = step1.load()
    names = [n for n in rows[0] if n[-1] not in "+-"]
    keep = [k for k, n in enumerate(names) if n not in HEADLINE]
    names = [names[k] for k in keep]
    X = [[x[k] for k in keep] for x in X]

    # Learn from the youngsters and, taking turns, the players most like each of them.
    chosen = list(YOUNGSTERS)
    near = {y: iter(sorted(range(len(X)), key=lambda i: math.dist(X[i], X[y])))
            for y in YOUNGSTERS}
    while len(chosen) < step1.BUDGET:
        for y in YOUNGSTERS[:step1.BUDGET - len(chosen)]:
            chosen.append(next(i for i in near[y] if i not in chosen))
    ovr = [label(i)["OVR+"] for i in chosen]
    model, error = step4.best_model([X[i] for i in chosen], ovr)

    spans = {}
    for n in names:
        xs = [float(r[n]) for r in rows]
        spans[n] = max(xs) - min(xs) or 1

    print(f"Labelled {spent()} players: the youngsters and players similar to them.")
    print(f"Typical error of the rating model (leave-one-out): {error:.2f} OVR points.\n")
    print(" row  OVR  work on              now  est. gain  runner-up")
    advice = {}
    for y in YOUNGSTERS:
        keeper = step3.is_keeper(rows[y])
        gains = {}
        for k, n in enumerate(names):
            now = float(rows[y][n])
            room = min(STEP, 99 - now)
            # Keepers train GK stats; outfield players train everything else.
            if n.startswith("GK ") == keeper and n not in STARS and room > 0:
                better = list(X[y])
                better[k] += room / spans[n]
                gains[n] = model(better) - model(X[y])
        first, second = sorted(gains, key=gains.get, reverse=True)[:2]
        advice[str(y)] = first
        print(f"{y:4} {label(y)['OVR+']:4.0f}  {first:19} {float(rows[y][first]):4.0f} "
              f"{gains[first]:+10.2f}  {second} ({gains[second]:+.2f})")

    print(f"\nEach gain is the model's estimate for adding up to {STEP} points to that stat alone.")
    print("These come from associations in a small sample, not proof of what training will do; "
          "close runners-up may be just as good.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
