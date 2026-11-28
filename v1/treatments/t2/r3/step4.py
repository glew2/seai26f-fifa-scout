"""Step 4: flag streaming scouting reports worth a closer look, one at a time.

Idea (same as step 1): a player is worth a look when he is young (age <= 23)
and his OVR+ is well above what is typical for his age. For each arriving
report we refit the OVR ~ Age trend on fifa1000.csv plus the reports already
seen (step1.fit_line / age_surplus), and flag the new player if his surplus
is in the top 10% of all surpluses seen so far. No future reports are used.
"""
import json
import os

from step1 import load, fit_line, age_surplus, OVR, AGE

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
MAX_AGE, TOP = 23, 0.10


def decide(history, report):
    """Return (flag, surplus, threshold) for one report given past rows only."""
    a, b = fit_line([r[AGE] for r in history], [r[OVR] for r in history])
    s = report[OVR] - (a + b * report[AGE])
    past = sorted(age_surplus(history), reverse=True)
    thr = past[max(0, int(len(past) * TOP) - 1)]
    return report[AGE] <= MAX_AGE and s >= thr, s, thr


if __name__ == "__main__":
    history = load()
    stream = load(STREAM)
    print(f"Loaded {len(history)} base players; streaming {len(stream)} reports.")
    print(f"Flag rule: age <= {MAX_AGE} and OVR surplus over age trend in top {TOP:.0%}.")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'surplus':>8} {'cutoff':>7}")
    flagged = []
    for i, rep in enumerate(stream):
        flag, s, thr = decide(history, rep)
        if flag:
            flagged.append(i)
            print(f"{i:>5} {int(rep[AGE]):>4} {int(rep[OVR]):>4} {s:>+8.1f} {thr:>+7.1f}  <- closer look")
        history.append(rep)
    print(f"Flagged {len(flagged)} of {len(stream)} reports.")
    print(json.dumps({"flagged": flagged}))
