"""Step 7: Best trade-offs between how good a player is and how young he is.

Approach: compute the Pareto front over (OVR+ to maximize, Age- to minimize).
A player is on the front if no other player is at least as good on both
counts and strictly better on one. Players with identical (age, OVR) are
all kept. The front is listed from youngest to oldest.
"""
import json

from step1 import load_rows


def dominates(a, b):
    """True if player a is at least as good as b on both goals and better on one."""
    return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
            and (a["OVR+"] > b["OVR+"] or a["Age-"] < b["Age-"]))


def main():
    rows = load_rows()
    front = [i for i, r in enumerate(rows)
             if not any(dominates(o, r) for o in rows)]
    front.sort(key=lambda i: (rows[i]["Age-"], -rows[i]["OVR+"], i))

    print(f"Loaded {len(rows)} players.")
    print(f"Best trade-offs between rating and youth ({len(front)} players, "
          "no one is both younger and better):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4}")
    for i in front:
        print(f"{i:>5} {int(rows[i]['Age-']):>4} {int(rows[i]['OVR+']):>4}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
