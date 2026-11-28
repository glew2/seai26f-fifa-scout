"""Step 7: best trade-offs between how good a player is and how young he is.

A player is on the trade-off front (Pareto front) when no other player is
at least as good on both goals (OVR+ higher is better, Age- lower is better)
and strictly better on one. Reuses step1's loader.
"""
import json

from step1 import load


def pareto_front(rows):
    """Rows not dominated on (max OVR+, min Age-)."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["Age-"], -rows[i]["OVR+"]))
    front, best = [], float("-inf")
    for i in order:
        ovr = rows[i]["OVR+"]
        if ovr > best:
            front.append(i)
            best = ovr
        elif ovr == best and front and rows[front[-1]]["Age-"] == rows[i]["Age-"]:
            front.append(i)  # exact tie with a front player: also undominated
    return front


def main():
    rows = load()
    front = pareto_front(rows)
    print("Best trade-offs between rating and youth (no player is both younger and better):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4}")
    for i in front:
        print(f"{i:>5} {int(rows[i]['Age-']):>4} {int(rows[i]['OVR+']):>4}")
    print(f"{len(front)} of {len(rows)} players are on the trade-off front.")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
