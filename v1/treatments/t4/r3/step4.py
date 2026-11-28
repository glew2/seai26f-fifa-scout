"""Step 4: flag promising players as scouting reports stream in, one at a time.

Approach: reuse step1's "unusually good for their age" idea, online.
1. From fifa1000.csv, set the bar: the score of step1's 10th-best young player.
2. For each new report, in file order, refit the age curve on fifa1000 plus
   the reports seen so far (including this one). No later reports are used.
3. Flag the report right away if the player is young (age <= 23) and his
   age-adjusted score reaches the bar.
"""
import json
import os

import numpy as np

from step1 import load_data, age_adjusted_scores, find_unusually_good_young, YOUNG_MAX_AGE

STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")


def stream_flags(header, data, stream):
    """Yield (row, age, ovr, score, flagged) for each report, deciding as it arrives."""
    o, a = header.index("OVR+"), header.index("Age-")
    bar = find_unusually_good_young(header, data)[-1][4]
    pool = data[:, [o, a]].copy()
    for i, rep in enumerate(stream):
        pool = np.vstack([pool, rep[[o, a]]])
        score = age_adjusted_scores(pool[:, 0], pool[:, 1])[0][-1]
        yield i, int(rep[a]), int(rep[o]), float(score), bool(rep[a] <= YOUNG_MAX_AGE and score >= bar), bar


def main():
    header, data = load_data()
    _, stream = load_data(STREAM_PATH)
    print(f"Reference: {len(data)} players. Streaming {len(stream)} reports.")
    flagged = []
    for i, age, ovr, score, flag, bar in stream_flags(header, data, stream):
        if i == 0:
            print(f"Flag if age <= {YOUNG_MAX_AGE} and age-adjusted score >= {bar:.2f} sd.\n")
            print(f"{'Row':>5} {'Age':>4} {'OVR':>4} {'Score(sd)':>10}  Decision")
        if flag:
            flagged.append(i)
            print(f"{i:>5} {age:>4} {ovr:>4} {score:>10.2f}  CLOSER LOOK")
    print(f"\nFlagged {len(flagged)} of {len(stream)} reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
