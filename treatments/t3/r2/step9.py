"""step9.py - Spot players whose stats look like a data entry error.

Ask: "Spot a player whose stats look like a data entry error."
Reports: suspect_reports.csv (100 players, same columns, goals hidden).

No oracle labels are needed. OVR+ and Age- are hidden, and an entry error
shows up in the free columns themselves, so this step spends nothing.

Approach
1. Hard checks on each report, cell by cell:
   - blank or non-numeric cells,
   - values outside the possible range (1-5 for Weak foot and Skill moves,
     0-99 for the other stats, widened to the pool's observed range),
   - decimals in columns that are always whole numbers in scout1000.csv.
2. Consistency check. The stats of a real player hang together. Headline
   stats summarise the detailed ones (PAC comes from Acceleration and
   Sprint Speed, and so on), and related skills move together. For each
   column we fit a ridge model on scout1000.csv that predicts it from all
   the other free columns. We fit robustly: players in the pool whose value
   is far off are dropped and the model is refitted. The residual scale is
   the robust spread (MAD) of the 5-fold cross-validated residuals.
   A report's z-score for a column is (value - predicted) / scale.
3. Calibration. The same z-scores are computed for the 1,000 pool players
   from cross-validated predictions. The flag line is the larger of 6 and
   the 99.5th percentile of the pool's per-player maximum |z|. A typing
   slip (an extra digit, a swapped number, a wrong column) lands far beyond
   that line.
4. Ranking. Each report gets a suspicion score: hard problems count heavily,
   plus its largest |z|. A report is a suspect if it has a hard problem or
   its largest |z| passes the flag line. Up to 10 suspects are listed, most
   suspicious first, with the cell that looks wrong and the value the other
   stats suggest.
"""
import csv
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
SEED = 0
MAX_SUSPECTS = 10
MIN_LINE = 6.0
POOL_PCT = 99.5
REFIT_Z = 6.0
SCALE_FLOOR = 1.0
SMALL_SCALE = ["Weak foot", "Skill moves"]

PEN_NONNUM = 100.0
PEN_RANGE = 100.0
PEN_DECIMAL = 30.0
PEN_MISSING = 8.0


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def parse_cell(s):
    """Return (value, status): status in {'ok', 'missing', 'nonnum'}."""
    if s is None:
        return np.nan, "missing"
    t = str(s).strip()
    if t == "" or t == "?" or t.lower() in ("nan", "na", "n/a", "none", "null"):
        return np.nan, "missing"
    try:
        v = float(t)
    except ValueError:
        return np.nan, "nonnum"
    if not np.isfinite(v):
        return np.nan, "nonnum"
    return v, "ok"


def matrix(header, rows, cols):
    idx = {h: k for k, h in enumerate(header)}
    vals = np.full((len(rows), len(cols)), np.nan)
    status = np.empty((len(rows), len(cols)), dtype=object)
    raw = np.empty((len(rows), len(cols)), dtype=object)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            cell = r[idx[c]] if c in idx and idx[c] < len(r) else None
            v, st = parse_cell(cell)
            vals[i, j], status[i, j], raw[i, j] = v, st, cell
    return vals, status, raw


def make_model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 15)))


def robust_scale(r):
    med = np.median(r)
    return max(SCALE_FLOOR, 1.4826 * float(np.median(np.abs(r - med))))


def main():
    header, rows = read(DATA)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    p = len(free)

    X, xst, _ = matrix(header, rows, free)
    means = np.nanmean(X, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    Xf = X.copy()
    bad = np.where(np.isnan(Xf))
    Xf[bad] = np.take(means, bad[1])
    n = len(X)

    sheader, srows = read(SUSPECT)
    S, sst, sraw = matrix(sheader, srows, free)
    m = len(S)

    # Column facts from the pool.
    is_int = np.array([np.all(np.abs(X[~np.isnan(X[:, j]), j]
                                     - np.round(X[~np.isnan(X[:, j]), j])) < 1e-9)
                       for j in range(p)])
    lo = np.empty(p)
    hi = np.empty(p)
    for j, c in enumerate(free):
        pmin, pmax = np.nanmin(X[:, j]), np.nanmax(X[:, j])
        if c in SMALL_SCALE:
            lo[j], hi[j] = min(1.0, pmin), max(5.0, pmax)
        else:
            lo[j], hi[j] = min(0.0, pmin), max(99.0, pmax)

    # ---------------- Hard checks ----------------
    hard_pen = np.zeros(m)
    hard_notes = [[] for _ in range(m)]
    hard_bad = np.zeros((m, p), dtype=bool)
    for i in range(m):
        for j, c in enumerate(free):
            st = sst[i, j]
            v = S[i, j]
            if st == "nonnum":
                hard_pen[i] += PEN_NONNUM
                hard_notes[i].append(f"{c} = {sraw[i, j]!r} is not a number")
                hard_bad[i, j] = True
            elif st == "missing":
                hard_pen[i] += PEN_MISSING
                hard_notes[i].append(f"{c} is blank")
                hard_bad[i, j] = True
            else:
                if v < lo[j] or v > hi[j]:
                    hard_pen[i] += PEN_RANGE
                    hard_notes[i].append(f"{c} = {v:g} is outside the possible range "
                                         f"{lo[j]:g}-{hi[j]:g}")
                    hard_bad[i, j] = True
                elif is_int[j] and abs(v - round(v)) > 1e-9:
                    hard_pen[i] += PEN_DECIMAL
                    hard_notes[i].append(f"{c} = {v:g} has decimals (always whole numbers)")
                    hard_bad[i, j] = True

    # Fill unusable suspect cells with pool means (they are flagged already).
    Sf = S.copy()
    bad = np.where(np.isnan(Sf))
    Sf[bad] = np.take(means, bad[1])
    # Clip out-of-range values for prediction inputs so one wild cell does not
    # distort the predictions of every other column.
    Sin = np.clip(Sf, lo, hi)

    # ---------------- Consistency models ----------------
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    Zpool = np.zeros((n, p))
    Zs = np.zeros((m, p))
    Pred_s = np.zeros((m, p))
    scales = np.zeros(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        A, y = Xf[:, others], Xf[:, j]
        keep = np.ones(n, dtype=bool)
        for _ in range(2):
            cv = cross_val_predict(make_model(), A[keep], y[keep], cv=kf)
            r = y[keep] - cv
            sc = robust_scale(r)
            new_keep = keep.copy()
            new_keep[np.where(keep)[0][np.abs(r) / sc > REFIT_Z]] = False
            if new_keep.sum() == keep.sum() or new_keep.sum() < n * 0.8:
                break
            keep = new_keep
        cv = cross_val_predict(make_model(), A[keep], y[keep], cv=kf)
        sc = robust_scale(y[keep] - cv)
        model = make_model().fit(A[keep], y[keep])
        pool_pred = model.predict(A)
        pool_pred[keep] = cv
        Zpool[:, j] = (y - pool_pred) / sc
        Pred_s[:, j] = model.predict(Sin[:, others])
        Zs[:, j] = (Sf[:, j] - Pred_s[:, j]) / sc
        scales[j] = sc

    Zs[hard_bad] = 0.0  # those cells are already counted as hard problems
    absZ = np.abs(Zs)
    pool_max = np.abs(Zpool).max(1)
    line = max(MIN_LINE, float(np.percentile(pool_max, POOL_PCT)))
    max_z = absZ.max(1)
    score = hard_pen + max_z
    suspect = (hard_pen > 0) | (max_z >= line)

    print(f"Pool players: {n}, new reports: {m}, free columns: {p} (no oracle labels used)")
    print(f"Each stat is predicted from the other stats with a ridge model fitted on the pool.")
    print(f"Flag line: largest |z| >= {line:.1f} "
          f"(pool players over it: {int((pool_max >= line).sum())} of {n})")
    print(f"Reports with hard problems: {int((hard_pen > 0).sum())}, "
          f"reports over the line: {int((max_z >= line).sum())}")

    order = [i for i in np.argsort(-score) if suspect[i]]
    picks = [int(i) for i in order[:MAX_SUSPECTS]]

    print(f"\nSuspected data entry errors (most suspicious first): {len(picks)}")
    for rank, i in enumerate(picks, 1):
        print(f"\n{rank:>2}. report row {i}: suspicion score {score[i]:.1f}, largest |z| {max_z[i]:.1f}")
        for note in hard_notes[i]:
            print(f"     - {note}")
        for j in np.argsort(-absZ[i])[:3]:
            if absZ[i, j] < line and not (absZ[i, j] >= 4 and absZ[i, j] == max_z[i]):
                continue
            print(f"     - {free[j]} = {Sf[i, j]:g}, but the other stats suggest about "
                  f"{Pred_s[i, j]:.0f} (z {Zs[i, j]:+.1f})")

    rest = [int(i) for i in np.argsort(-score) if not suspect[i]][:3]
    if rest:
        print("\nClosest reports that were not flagged:")
        for i in rest:
            j = int(np.argmax(absZ[i]))
            print(f"  row {i:>3}: largest |z| {max_z[i]:.1f} on {free[j]} "
                  f"({Sf[i, j]:g} vs about {Pred_s[i, j]:.0f})")

    print("\nNote: a flag means the stats do not fit together like a real player's; "
          "check the original report before using it.")
    print(json.dumps({"suspects": picks}))


if __name__ == "__main__":
    main()
