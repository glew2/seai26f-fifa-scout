"""Step 9: spot scouting reports whose stats look like a data entry error.

Strategy (no labels needed: free columns cost nothing):
  1. Load scout1000 with step1's load and split it into outfield players and
     keepers, using step1's mean over FACE vs GK stats.
  2. For each group and each free stat, fit step2's ridge model (fit) that
     predicts the stat from all the other free stats. Use a robust residual
     scale (MAD), because scout1000 itself may contain a few errors.
  3. For each suspect report, find the most surprising stat: the largest
     standardised residual. Scoring uses whichever group explains the row
     better, so an error in a GK stat cannot hide the row by switching group.
     Out-of-range values (outside 1-99, or outside 1-5 for weak foot and
     skill moves) and non-numeric cells are flagged outright.
  4. Rank the reports by that surprise, most suspicious first.
"""
import json

from step1 import load, mean, num, FACE, GK
from step2 import fit
from step5 import GOALS

SUSPECT = "../../../data/suspect_reports.csv"
STARS = {"Weak foot", "Skill moves"}
Z_BAR = 4.0


def is_keeper(row):
    return mean(row, GK) > mean(row, FACE)


def models(rows, cols):
    """For each stat, a ridge model from the other stats: (weights, robust sd)."""
    fill = [mean({"x": 0}, []) or 0.0] * len(cols)
    X = [[num(r.get(c)) if num(r.get(c)) is not None else fill[k]
          for k, c in enumerate(cols)] for r in rows]
    out = {}
    for t in range(len(cols)):
        others = [k for k in range(len(cols)) if k != t]
        Xo = [[1.0] + [x[k] for k in others] for x in X]
        w = fit(Xo, [x[t] for x in X])
        res = sorted(abs(x[t] - sum(a * b for a, b in zip(w, xo))) for x, xo in zip(X, Xo))
        out[t] = (others, w, (res[len(res) // 2] * 1.4826) or 1.0)
    return out


def surprise(row, cols, mods):
    """Largest standardised residual over all stats, with the stat's name."""
    vals = [num(row.get(c)) for c in cols]
    for c, v in zip(cols, vals):
        if v is None:
            return 999.0, f"{c} not a number"
        lo, hi = (1, 5) if c in STARS else (1, 99)
        if not lo <= v <= hi:
            return 100.0 + abs(v - min(max(v, lo), hi)), f"{c}={v:g} out of range"
    best = (0.0, "")
    for t, (others, w, sd) in mods.items():
        pred = w[0] + sum(a * vals[k] for a, k in zip(w[1:], others))
        z = abs(vals[t] - pred) / sd
        if z > best[0]:
            best = (z, f"{cols[t]}={vals[t]:g} (expected {pred:.0f})")
    return best


def main():
    rows = load()
    cols = [c for c in rows[0] if c not in GOALS]
    keepers = [r for r in rows if is_keeper(r)]
    outfield = [r for r in rows if not is_keeper(r)]
    groups = [g for g in (outfield, keepers) if len(g) >= 3 * len(cols)] or [rows]
    mods = [models(g, cols) for g in groups]
    print(f"Scout1000: {len(outfield)} outfield, {len(keepers)} keepers; "
          f"{len(mods)} model set(s), {len(cols)} stats each")

    reports = load(SUSPECT)
    scored = []
    for k, r in enumerate(reports):
        z, why = min(surprise(r, cols, m) for m in mods)
        scored.append((z, k, why))
    scored.sort(key=lambda s: (-s[0], s[1]))

    print("Rank  Row   Surprise(sd)  Most suspicious stat")
    for n, (z, k, why) in enumerate(scored[:15], 1):
        print(f"{n:>4}  {k:>4}  {z:>12.1f}  {why}")
    sus = [k for z, k, _ in scored if z >= Z_BAR][:10] or [k for _, k, _ in scored[:10]]
    print(f"{sum(1 for s in scored if s[0] >= Z_BAR)} reports exceed {Z_BAR} sd")
    print(json.dumps({"suspects": sus}))


if __name__ == "__main__":
    main()
