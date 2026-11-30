"""
step9.py - "Spot a player whose stats look like a data entry error"

Approach (no labels needed, so none are bought):
  1. Read the free columns of the 1,000 pool players (our picture of what
     normal reports look like) and of the 100 reports in
     suspect_reports.csv. Line the columns up by name.
  2. Hard checks on each suspect report:
       - values that cannot be read as numbers, or blank fields,
       - values outside the possible range (ratings outside 1..99,
         Weak foot / Skill moves outside 1..5),
       - fractions in columns that are always whole numbers in the pool.
  3. Consistency check: the stats of a real player hang together. Finishing
     goes with SHO, Acceleration goes with PAC, and a keeper's GK block
     matches his headline stats. For every column, an extra-trees model
     predicts it from all the other columns.
       - On the pool, out-of-fold residuals give a robust (MAD) scale for
         each column's normal error.
       - Each suspect stat gets a robust z-score: (value - prediction) / scale.
     A typo shows up as one stat far from where its other stats put it.
  4. Suspicion score = largest |z| in the report, plus a little for a second
     odd stat, plus a large penalty for each hard-check failure. The alarm
     line is the 99th percentile of the same score on the pool, using
     out-of-fold residuals. Reports above the line are suspects, most
     suspicious first, at most 10. The most suspicious report is always
     listed.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

RNG = 42
N_TREES = 40
FOLDS = 3
HARD_PENALTY = 100.0
BLANK_PENALTY = 8.0
MAX_OUT = 10


def find_file(name):
    rel = os.path.join("..", "..", "..", "data", name)
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def read_csv(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def free_names(header):
    return [h for h in header if not (h.endswith("+") or h.endswith("-"))]


def parse(header, rows, names):
    """Return values (nan where missing), blank mask, unparseable mask."""
    pos = {h: i for i, h in enumerate(header)}
    n, m = len(rows), len(names)
    X = np.full((n, m), np.nan)
    blank = np.zeros((n, m), dtype=bool)
    bad = np.zeros((n, m), dtype=bool)
    for r, row in enumerate(rows):
        for j, nm in enumerate(names):
            i = pos.get(nm)
            v = row[i].strip() if i is not None and i < len(row) else ""
            if v in ("", "?"):
                blank[r, j] = True
                continue
            try:
                X[r, j] = float(v)
                if not np.isfinite(X[r, j]):
                    X[r, j] = np.nan
                    bad[r, j] = True
            except ValueError:
                bad[r, j] = True
    return X, blank, bad


def make_model(seed):
    return ExtraTreesRegressor(n_estimators=N_TREES, max_features=0.5,
                               min_samples_leaf=2, random_state=seed, n_jobs=-1)


def row_scores(Z):
    A = np.sort(np.abs(Z), axis=1)[:, ::-1]
    second = A[:, 1] if A.shape[1] > 1 else 0.0
    return A[:, 0] + 0.25 * second


def main():
    ph, prow = read_csv(find_file("scout1000.csv"))
    names = free_names(ph)
    Xp, _, _ = parse(ph, prow, names)
    med = np.nanmedian(Xp, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    rr, cc = np.where(np.isnan(Xp))
    Xp[rr, cc] = med[cc]
    n, m = Xp.shape

    sh, srow = read_csv(find_file("suspect_reports.csv"))
    Xs_raw, blank, bad = parse(sh, srow, names)
    ns = len(Xs_raw)
    print(f"Pool: {n} players; suspect reports: {ns}; {m} free columns")

    # ---- hard checks ----
    is_int = np.all(np.abs(Xp - np.round(Xp)) < 1e-9, axis=0)
    pmax = Xp.max(0)
    hard = [[] for _ in range(ns)]
    for r in range(ns):
        for j, nm in enumerate(names):
            if bad[r, j]:
                hard[r].append(f"{nm} unreadable")
                continue
            if blank[r, j]:
                continue
            v = Xs_raw[r, j]
            if pmax[j] <= 5.5:
                lo, hi = 1, 5
            else:
                lo, hi = 1, 99
            if v < lo or v > hi:
                hard[r].append(f"{nm}={v:g} outside {lo}-{hi}")
            elif is_int[j] and abs(v - round(v)) > 1e-9:
                hard[r].append(f"{nm}={v:g} not a whole number")
    Xs = Xs_raw.copy()
    rr, cc = np.where(np.isnan(Xs))
    Xs[rr, cc] = med[cc]

    # ---- consistency models ----
    oof = np.zeros_like(Xp)
    pred_s = np.zeros_like(Xs)
    kf = KFold(FOLDS, shuffle=True, random_state=RNG)
    for j in range(m):
        others = [k for k in range(m) if k != j]
        for tr, te in kf.split(Xp):
            mdl = make_model(RNG + j).fit(Xp[tr][:, others], Xp[tr, j])
            oof[te, j] = mdl.predict(Xp[te][:, others])
        mdl = make_model(RNG + j).fit(Xp[:, others], Xp[:, j])
        pred_s[:, j] = mdl.predict(Xs[:, others])

    res_p = Xp - oof
    scale = 1.4826 * np.median(np.abs(res_p - np.median(res_p, 0)), axis=0)
    scale = np.maximum(scale, np.maximum(0.5, 0.1 * Xp.std(0)))
    Zp = res_p / scale
    Zs = (Xs - pred_s) / scale
    Zs[blank | bad] = 0.0  # judged by the hard checks instead

    pool_score = row_scores(Zp)
    alarm = float(np.quantile(pool_score, 0.99))
    score = row_scores(Zs)
    score += HARD_PENALTY * np.array([len(h) for h in hard])
    score += BLANK_PENALTY * blank.sum(1)
    print(f"Alarm line (99th percentile of pool consistency score): {alarm:.2f}")

    order = np.argsort(-score)
    suspects = [int(r) for r in order if score[r] > alarm][:MAX_OUT]
    if not suspects:
        suspects = [int(order[0])]

    print(f"\nMost suspicious reports:")
    print(f"{'row':>4} {'score':>8}  {'worst stat':<20} {'value':>7} "
          f"{'expected':>9} {'z':>7}  notes")
    for r in order[:max(15, len(suspects))]:
        j = int(np.argmax(np.abs(Zs[r])))
        notes = "; ".join(hard[r])
        if blank[r].any():
            bl = ", ".join(names[k] for k in np.where(blank[r])[0])
            notes = (notes + "; " if notes else "") + f"blank: {bl}"
        flag = "*" if int(r) in suspects else " "
        print(f"{r:>4}{flag}{score[r]:>8.2f}  {names[j]:<20} {Xs[r, j]:>7.1f} "
              f"{pred_s[r, j]:>9.1f} {Zs[r, j]:>+7.1f}  {notes}")
    print(f"\n{len(suspects)} report(s) flagged as likely data entry errors "
          f"(marked *).")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
