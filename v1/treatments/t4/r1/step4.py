"""Step 4: flag stream reports worth a closer look, one report at a time.

Idea (reuses step 1): a report is worth a closer look if the player is young
and unusually good for his age - i.e. he would enter step 1's top-10
"unusually good young players" list, computed on fifa1000.csv plus every
report seen so far (including this one). No later reports are used.
"young" stays fixed at the fifa1000 youngest-quarter age cut-off.
"""
import json
import os

import numpy as np

from step1 import load, unusually_good_young

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")


def stream_flags(header, X, S, k=10):
    """Decide on each stream row in order; return (flags, z of each report)."""
    max_age = np.percentile(X[:, header.index("Age-")], 25)
    flags, zs = [], []
    pool = X
    for j, row in enumerate(S):
        pool = np.vstack([pool, row])      # only base data + reports seen so far
        picks, z, _, _, _ = unusually_good_young(header, pool, max_age=max_age, k=k)
        new = len(pool) - 1
        zs.append(float(z[new]))
        if new in picks:
            flags.append(j)
    return flags, zs, max_age


def main():
    header, X = load()
    sh, S = load(STREAM)
    S = S[:, [sh.index(c) for c in header]]
    flags, zs, max_age = stream_flags(header, X, S)
    age, ovr = S[:, header.index("Age-")], S[:, header.index("OVR+")]
    print(f"Base players: {len(X)}; stream reports: {len(S)}; "
          f"'young' means age <= {max_age:.0f}")
    print("Flag = would enter the current top-10 'unusually good young' list\n")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'score':>6}")
    for j in flags:
        print(f"{j:>5} {age[j]:>4.0f} {ovr[j]:>4.0f} {zs[j]:>6.2f}")
    print(f"\nFlagged {len(flags)} of {len(S)} reports")
    print(json.dumps({"flagged": flags}))


if __name__ == "__main__":
    main()
