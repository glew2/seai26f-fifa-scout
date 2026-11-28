"""Step 9: spot scouting reports whose stats look like data entry errors.

Idea: compare each new report against what is normal in fifa1000.csv.
Two checks, both as "how many standard deviations off":
  1. Per-column z-score against the base data (catches impossible values such
     as 999, negative numbers, or an age of 150).
  2. OVR+ vs the step-2 ridge model's prediction from the other stats
     (catches a rating that does not fit the player's own stats).
A report's suspicion score is the largest of these; most suspicious first.
"""
import json
import os

from step1 import load, OVR
from step2 import fit_ridge

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
FLAG = 5.0  # z above this is very unlikely for a genuine report


def col_stats(rows, cols):
    n = len(rows)
    mu = {c: sum(r[c] for r in rows) / n for c in cols}
    sd = {c: (sum((r[c] - mu[c]) ** 2 for r in rows) / n) ** 0.5 or 1.0 for c in cols}
    return mu, sd


def suspicion(rep, cols, mu, sd, pred, res_sd):
    """Return (score, reason) for one report."""
    worst = max(cols, key=lambda c: abs(rep[c] - mu[c]) / sd[c])
    z_col = abs(rep[worst] - mu[worst]) / sd[worst]
    p = pred(rep)
    z_ovr = abs(rep[OVR] - p) / res_sd
    if z_ovr > z_col:
        return z_ovr, f"OVR {rep[OVR]:.0f} vs ~{p:.0f} expected from stats"
    return z_col, f"{worst} = {rep[worst]:g} (typical {mu[worst]:.0f} +/- {sd[worst]:.0f})"


if __name__ == "__main__":
    base = load()
    reports = load(SUSPECT)
    cols = list(base[0])
    feats = [k for k in cols if k != OVR]
    mu, sd = col_stats(base, cols)
    pred = fit_ridge(base, feats)
    res_sd = (sum((r[OVR] - pred(r)) ** 2 for r in base) / len(base)) ** 0.5 or 1.0

    scored = [(i, *suspicion(r, cols, mu, sd, pred, res_sd)) for i, r in enumerate(reports)]
    scored.sort(key=lambda t: -t[1])
    top = scored[:10]

    print(f"Loaded {len(base)} base players; checking {len(reports)} new reports.")
    print(f"Score = worst z-score (per-column vs base data, or OVR vs model; "
          f"model residual sd {res_sd:.2f}). Flag if > {FLAG:g}.")
    print(f"{'rank':>4} {'row':>5} {'score':>7}  reason")
    for n, (i, s, why) in enumerate(top, 1):
        mark = "  <- likely entry error" if s > FLAG else ""
        print(f"{n:>4} {i:>5} {s:>7.1f}  {why}{mark}")
    print(f"{sum(s > FLAG for _, s, _ in scored)} reports exceed the flag level.")
    print(json.dumps({"suspects": [i for i, _, _ in top]}))
