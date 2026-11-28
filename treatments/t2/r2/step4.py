"""Step 4: flag stream reports worth a closer look, one at a time.

Reuses step1's idea: a player is worth a closer look when he is young
(Age <= YOUNG_MAX) and his OVR+ is unusually far above same-age peers.
The bar is set from fifa1000.csv: the z-surplus of step1's 10th-best
young gem. Each report is judged as it arrives, against an age baseline
built from fifa1000.csv plus all reports seen so far, including this one.
"""
import json

from step1 import load, age_baseline, young_gems, YOUNG_MAX

STREAM = "../../../data/stream_reports.csv"


def main():
    known = load()
    bar = young_gems(known, k=10)[-1][0]  # z of 10th-best young gem in known data
    print(f"Bar for a closer look: age <= {YOUNG_MAX} and z-surplus >= {bar:.2f}")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z-surplus':>10}")

    seen = list(known)
    flagged = []
    for i, r in enumerate(load(STREAM)):  # one report at a time, in file order
        seen.append(r)
        age = int(r["Age-"])
        if age > YOUNG_MAX:
            continue
        mean, sd = age_baseline(seen)[age]
        z = (r["OVR+"] - mean) / sd
        if z >= bar:
            flagged.append(i)
            print(f"{i:>5} {age:>4} {int(r['OVR+']):>4} {z:>10.2f}  <- worth a closer look")

    print(f"Flagged {len(flagged)} of {len(seen) - len(known)} reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
