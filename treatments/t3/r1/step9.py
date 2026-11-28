"""step9.py - Spot scouting reports whose stats look like data entry errors.

No labels are needed: an entry error shows up in the free columns. A wrong
value breaks the normal links between a player's stats. Example links: PAC
follows Acceleration and Sprint Speed, and keeper stats move together.

Strategy (label budget: 50 players, none used here):
  1. Read the free columns of the 1,000-player pool. Treat the pool as clean
     reference data. Read the 100 suspect reports in the pool's column order.
  2. Hard checks:
       - a stat outside 0..99,
       - Weak foot or Skill moves outside 1..5, or not a whole number.
     Any of these is an error for certain.
  3. Soft checks, called "consistency":
       - For each column, fit a ridge model on the pool that predicts the
         column from all the other columns.
       - Calibrate on the pool with 5-fold out-of-fold residuals. A cell's
         score is |residual| divided by the pool's 99th percentile of
         |residual| for that column. A score above 1 is rarer than 1 in 100.
       - A row's score is its worst cell.
  4. Set a bar: the 99th percentile of pool row scores. Reports above the bar
     are suspects. Rank them by score, keep at most 10, and say which stat
     looks wrong and what value was expected.
"""
import csv
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from oracle import spent
except Exception:  # oracle not needed for this step
    def spent():
        return 0

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
SEED = 0
CELL_Q = 99.0
ROW_Q = 99.0
MAX_OUT = 10
SMALL = {"Weak foot", "Skill moves"}


def num(v):
    v = v.strip()
    if v in ("", "?"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return [h.strip() for h in rows[0]], rows[1:]


def load_pool(path):
    header, data = read(path)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array([[num(r[j]) if j < len(r) else np.nan for j in free_idx]
                  for r in data], dtype=float)
    return [header[j] for j in free_idx], X


def load_aligned(path, cols):
    header, data = read(path)
    pos = {h: j for j, h in enumerate(header)}
    X = np.array([[num(r[pos[c]]) if c in pos and pos[c] < len(r) else np.nan
                   for c in cols] for r in data], dtype=float)
    return X


def fill(X, med):
    X = X.copy()
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return X


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))


def main():
    cols, Xp_raw = load_pool(PATH)
    med = np.nanmedian(Xp_raw, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xp = fill(Xp_raw, med)
    Xs_raw = load_aligned(SUSPECT_PATH, cols)
    miss = np.isnan(Xs_raw)
    Xs = fill(Xs_raw, med)
    n, m = Xp.shape
    ns = len(Xs)
    print(f"Pool: {n} players; suspect reports: {ns}; free columns: {m}")

    # ---- 1. hard checks -----------------------------------------------------
    hard = np.zeros((ns, m))
    for j, c in enumerate(cols):
        v = Xs_raw[:, j]
        ok = ~np.isnan(v)
        if c in SMALL:
            bad = ok & ((v < 1) | (v > 5) | (np.abs(v - np.round(v)) > 1e-9))
            hard[bad, j] = 10.0 + np.abs(v[bad] - np.clip(v[bad], 1, 5))
        else:
            bad = ok & ((v < 0) | (v > 99))
            hard[bad, j] = 10.0 + np.abs(v[bad] - np.clip(v[bad], 0, 99)) / 10.0

    # ---- 2. consistency checks (fit on the pool, calibrate out-of-fold) -----
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    q = np.zeros(m)
    pool_cell = np.zeros((n, m))
    pred_s = np.zeros((ns, m))
    for j in range(m):
        others = [k for k in range(m) if k != j]
        oof = np.zeros(n)
        for tr, te in kf.split(Xp):
            mdl = ridge().fit(Xp[tr][:, others], Xp[tr, j])
            oof[te] = mdl.predict(Xp[te][:, others])
        r = np.abs(Xp[:, j] - oof)
        q[j] = max(float(np.percentile(r, CELL_Q)), 1e-6, 0.05 * Xp[:, j].std())
        pool_cell[:, j] = r / q[j]
        mdl = ridge().fit(Xp[:, others], Xp[:, j])
        pred_s[:, j] = mdl.predict(Xs[:, others])
    # missing cells: replace the median with the model's guess
    Xs2 = np.where(miss, pred_s, Xs)
    for j in range(m):
        others = [k for k in range(m) if k != j]
        mdl = ridge().fit(Xp[:, others], Xp[:, j])
        pred_s[:, j] = mdl.predict(Xs2[:, others])
    soft = np.abs(Xs2 - pred_s) / q
    soft[miss] = 0.0
    cell = np.maximum(soft, hard)

    pool_row = pool_cell.max(1)
    bar = float(np.percentile(pool_row, ROW_Q))
    row_score = cell.max(1)
    worst = cell.argmax(1)
    print(f"Bar (p{ROW_Q:.0f} of pool row scores): {bar:.2f}; "
          f"pool rows above it: {int((pool_row > bar).sum())}")
    if miss.any():
        print(f"Missing cells in suspect reports: {int(miss.sum())} "
              f"(filled, not counted as errors)")

    # ---- 3. report ------------------------------------------------------------
    order = np.argsort(-row_score)
    print(f"\n{'row':>4} {'score':>6} {'worst stat':>20} {'value':>7} "
          f"{'expected':>8}  reason")
    for i in order[:15]:
        j = worst[i]
        why = "out of valid range" if hard[i, j] > 0 else "breaks links to other stats"
        flag = "  <- suspect" if row_score[i] > bar else ""
        print(f"{int(i):>4} {row_score[i]:>6.2f} {cols[j]:>20} {Xs_raw[i, j]:>7.1f} "
              f"{pred_s[i, j]:>8.1f}  {why}{flag}")

    sus = [int(i) for i in order if row_score[i] > bar][:MAX_OUT]
    if not sus:
        sus = [int(order[0])]
    print(f"\nSuspect reports (most suspicious first): {sus}")
    for i in sus:
        top = np.argsort(-cell[i])[:3]
        parts = [f"{cols[j]}={Xs_raw[i, j]:.0f} (expected ~{pred_s[i, j]:.0f})"
                 for j in top if cell[i, j] > 1]
        print(f"  row {i}: " + ("; ".join(parts) if parts else "unusual overall pattern"))
    print("Note: a high score means the stats disagree with each other the way "
          "a typo would; an unusual but real player can also score high.")
    print(f"Labels used: {spent()} / 50")
    print(json.dumps({"suspects": sus}))


if __name__ == "__main__":
    main()
