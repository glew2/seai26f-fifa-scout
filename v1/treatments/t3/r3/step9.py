"""Step 9: "Spot a player whose stats look like a data entry error".

Reading of the ask:
  * The new reports are in suspect_reports.csv (100 players, same columns).
    Row numbers count its data rows from 0.
  * A "data entry error" is usually a single bad cell. Examples: a typo
    (7 instead of 77), swapped digits, a value in the wrong column, an
    impossible number, or a blank or non-numeric cell. Such a cell does not
    fit with the rest of the same player's stats.
  * Method:
      1. Hard checks (certain errors):
           - empty or non-numeric cells;
           - impossible values: stats outside 0..99, star scales
             (Weak foot, Skill moves) outside 1..5, age outside 14..50.
      2. Consistency check (likely errors). FIFA stats are strongly tied to
         each other: face stats summarise the detailed stats, and OVR follows
         from the stats. For every column we train a ridge model on the
         1,000 clean fifa1000 players that predicts it from all other columns.
           - The typical error of each model is measured robustly, using
             1.4826 * MAD of 5-fold out-of-fold residuals.
           - A report cell's surprise is |value - predicted| / typical error.
             When the other columns are used as inputs, they are clipped to
             the fifa1000 range, so one wild cell cannot spoil the predictions
             for the others.
      3. Row score = the worst cell's surprise. Hard errors get a score
         above every possible surprise value.
      4. Threshold: the 99.5th percentile of the same score computed
         out-of-fold on fifa1000 itself. That means about 1 clean player in
         200 would pass it by chance.
  * Output: up to 10 rows above the threshold, most suspicious first.
    For each row it shows the cell to re-check and its expected value.
"""
import csv
import json
import os
import time

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
STAR_SCALES = {"Weak foot", "Skill moves"}
AGE = "Age-"
SEED = 0
TOP_N = 10
THR_PCT = 99.5
MIN_SCALE = 0.5
HARD_BASE = 1000.0
ALPHAS = np.logspace(-3, 3, 25)


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    """Returns header, numeric matrix (NaN for bad cells), raw string cells."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows, raws = [], []
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            raw = [c.strip() for c in r[:len(header)]]
            raw += [""] * (len(header) - len(raw))
            rows.append([to_float(v) for v in raw])
            raws.append(raw)
    return header, np.array(rows, dtype=float).reshape(-1, len(header)), raws


def hard_range(name):
    if name in STAR_SCALES:
        return 1.0, 5.0
    if name == AGE:
        return 14.0, 50.0
    return 0.0, 99.0


def main():
    t0 = time.time()
    header, D, _ = load(DATA_PATH)
    p = len(header)
    med = np.nanmedian(D, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(D), med, D)
    lo, hi = X.min(axis=0), X.max(axis=0)

    # One "predict this column from the others" model per column.
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    models, scales = [], np.zeros(p)
    Z_train = np.zeros_like(X)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        mk = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        oof = cross_val_predict(mk(), X[:, others], X[:, j], cv=kf)
        r = X[:, j] - oof
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        scales[j] = max(s, MIN_SCALE)
        Z_train[:, j] = np.abs(r) / scales[j]
        models.append((others, mk().fit(X[:, others], X[:, j])))
    train_score = Z_train.max(axis=1)
    thr = float(np.percentile(train_score, THR_PCT))

    print(f"Reference: {len(X)} players, {p} columns from {DATA_PATH}")
    print(f"Consistency models: each column predicted from the others "
          f"(ridge, robust residual scale)")
    print(f"Clean-data worst-cell surprise: median {np.median(train_score):.2f}, "
          f"p{THR_PCT:g} = {thr:.2f}  -> suspect threshold {thr:.2f}")
    print()

    # Map suspect columns onto the reference columns.
    shead, S_raw, raws = load(SUSPECT_PATH)
    scol = {n: i for i, n in enumerate(shead)}
    n = len(S_raw)
    S = np.column_stack([S_raw[:, scol[h]] if h in scol else np.full(n, np.nan)
                         for h in header]) if n else np.zeros((0, p))
    missing = np.isnan(S)
    Sf = np.where(missing, med, S)
    Sc = np.clip(Sf, lo, hi)  # inputs for predictions: wild cells cannot spoil them

    # Hard checks.
    hard = np.zeros(n)
    hard_notes = [[] for _ in range(n)]
    for i in range(n):
        for j, h in enumerate(header):
            if missing[i, j]:
                rawv = raws[i][scol[h]] if h in scol else ""
                hard[i] = max(hard[i], HARD_BASE)
                hard_notes[i].append(f"{h}={'blank' if rawv == '' else repr(rawv)}")
                continue
            a, b = hard_range(h)
            v = S[i, j]
            if v < a or v > b:
                hard[i] = max(hard[i], HARD_BASE + abs(v - np.clip(v, a, b)))
                hard_notes[i].append(f"{h}={v:g} (allowed {a:g}..{b:g})")

    # Consistency surprises.
    pred = np.zeros_like(Sf)
    for j, (others, m) in enumerate(models):
        if n:
            pred[:, j] = m.predict(Sc[:, others])
    Z = np.abs(Sf - pred) / scales
    Z[missing] = 0.0
    worst = Z.argmax(axis=1) if n else np.array([], dtype=int)
    zmax = Z.max(axis=1) if n else np.array([])
    score = np.maximum(hard, zmax)
    second = np.sort(Z, axis=1)[:, -2] if n and p > 1 else np.zeros(n)

    print(f"Checked {n} reports from {SUSPECT_PATH}")
    print(f"{'row':>4} {'score':>8} {'worst cell':<20} {'value':>8} {'expected':>9}  notes")
    order = sorted(range(n), key=lambda i: (-score[i], -second[i], i))
    for i in order[:20]:
        j = worst[i]
        note = "HARD: " + "; ".join(hard_notes[i]) if hard_notes[i] else ""
        flag = "*" if score[i] > thr else " "
        print(f"{i:>4} {score[i]:>8.2f}{flag}{header[j]:<20} {Sf[i, j]:>8.1f} "
              f"{pred[i, j]:>9.1f}  {note}")
    print("(* = above threshold; showing the 20 highest-scoring reports)")
    print()

    suspects = [int(i) for i in order if score[i] > thr][:TOP_N]
    print(f"{sum(score > thr)} reports exceed the threshold; reporting top {len(suspects)}.")
    for i in suspects:
        j = worst[i]
        if hard_notes[i]:
            why = "impossible/missing value: " + "; ".join(hard_notes[i])
        else:
            why = (f"{header[j]} = {Sf[i, j]:g} but his other stats imply about "
                   f"{pred[i, j]:.0f} ({zmax[i]:.1f} typical errors off)")
        print(f"  row {i:>3}: {why}")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
