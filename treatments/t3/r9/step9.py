"""Step 9: spot scouting reports whose stats look like a data entry error.

Approach:
  * No labels are needed. Entry errors show up in the free stats, so the
    label budget is left untouched (0 of 50 spent).
  * Hard checks, using the 1,000-player pool as the reference:
      - a value outside the range ever seen in the pool, widened by a margin.
        Examples are an attribute above 99 or below 1, or a 1-5 star scale
        out of bounds;
      - a decimal value in a column that is always a whole number in the pool.
  * Soft check (consistency): stats are strongly tied to each other. For
    example, PAC is made from Acceleration and Sprint Speed, and GK stats move
    together. For every column we fit a Ridge model on the pool that predicts
    it from all other columns. The residual spread is measured robustly (MAD
    of 5-fold cross-validated residuals). A report's score for a column is
    its robust z-score: |actual - predicted| / spread.
  * A report's suspicion is its largest z-score. Any hard-check failure
    ranks above all soft scores. The flag threshold comes from the pool: the
    larger of 4.5 and the 99.5th percentile of the pool's own max-z. Only
    reports above it are listed, at most 10. If none pass, the single most
    extreme report is still shown.
"""
import csv
import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

DATA = "../../../data/scout1000.csv"
SUSPECT = "../../../data/suspect_reports.csv"
MAX_OUT = 10
MIN_Z = 4.5
SEED = 9


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r or all(not v.strip() for v in r):
            continue
        vals = []
        for v in r:
            try:
                vals.append(float(v.strip()))
            except ValueError:
                vals.append(float("nan"))
        vals += [float("nan")] * (len(header) - len(vals))
        data.append(vals[:len(header)])
    return header, np.array(data, dtype=float)


header, D = load(DATA)
sheader, S = load(SUSPECT)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_names = [h for i, h in enumerate(header) if i not in goal_cols]
P = D[:, [header.index(h) for h in feat_names]]
R_raw = np.column_stack([S[:, sheader.index(h)] if h in sheader else np.full(len(S), np.nan)
                         for h in feat_names])
n_pool, p = P.shape
m = len(R_raw)

col_mean = np.nanmean(P, axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
P = np.where(np.isnan(P), col_mean, P)
missing = np.isnan(R_raw)
R = np.where(missing, col_mean, R_raw)

# ---- hard checks ----
lo, hi = P.min(0), P.max(0)
span = hi - lo
star_like = hi <= 5.5
margin = np.where(star_like, 0.0, np.maximum(2.0, 0.05 * span))
lo_ok = np.where(star_like, 1.0, np.minimum(lo - margin, 1.0))
hi_ok = np.where(star_like, 5.0, np.maximum(hi + margin, 99.0))
lo_ok = np.maximum(lo_ok, 0.0)
hi_ok = np.minimum(hi_ok, 99.0) if np.all(hi <= 99) else hi_ok
int_col = np.all(np.abs(P - np.round(P)) < 1e-9, axis=0)

hard = np.zeros((m, p))
for j in range(p):
    v = R_raw[:, j]
    ok = ~np.isnan(v)
    below = ok & (v < lo_ok[j])
    above = ok & (v > hi_ok[j])
    hard[below, j] = 1 + (lo_ok[j] - v[below])
    hard[above, j] = 1 + (v[above] - hi_ok[j])
    if int_col[j]:
        frac = ok & (np.abs(v - np.round(v)) > 1e-6)
        hard[frac, j] = np.maximum(hard[frac, j], 1.0)

# ---- soft check: predict each column from the others ----
sc = StandardScaler().fit(P)
scale = np.where(sc.scale_ > 0, sc.scale_, 1.0)
Zp = (P - sc.mean_) / scale
Zr = (R - sc.mean_) / scale
Zr_clip = np.clip(Zr, -6, 6)  # keep one wild value from distorting other predictions

zs_pool = np.zeros((n_pool, p))
zs_rep = np.zeros((m, p))
pred_rep = np.zeros((m, p))
kf = KFold(5, shuffle=True, random_state=SEED)
for j in range(p):
    others = [k for k in range(p) if k != j]
    model = Ridge(alpha=1.0)
    cvp = cross_val_predict(model, Zp[:, others], Zp[:, j], cv=kf)
    res = Zp[:, j] - cvp
    spread = 1.4826 * np.median(np.abs(res - np.median(res)))
    spread = max(spread, 1e-3)
    zs_pool[:, j] = np.abs(res) / spread
    model.fit(Zp[:, others], Zp[:, j])
    pz = model.predict(Zr_clip[:, others])
    zs_rep[:, j] = np.abs(Zr[:, j] - pz) / spread
    pred_rep[:, j] = pz * scale[j] + sc.mean_[j]
zs_rep[missing] = 0.0

pool_max = zs_pool.max(1)
thr = max(MIN_Z, float(np.percentile(pool_max, 99.5)))
soft_score = zs_rep.max(1)
hard_score = hard.max(1)
score = np.where(hard_score > 0, 1000.0 + hard_score, soft_score)

print(f"Checked {m} reports against {n_pool} pool players; 0 labels spent.")
print(f"Consistency threshold (max robust z): {thr:.2f} "
      f"(pool 99.5th pct {np.percentile(pool_max, 99.5):.2f}).")
print(f"Hard-rule failures: {int((hard_score > 0).sum())} reports; "
      f"missing values in {int(missing.any(1).sum())} reports.")

order = np.argsort(-score)
flag = [int(r) for r in order if score[r] > thr][:MAX_OUT]
if not flag:
    flag = [int(order[0])]

print("\nMost suspicious reports:")
print(f"{'row':>4} {'score':>8}  worst stat            value  expected")
for r in flag:
    if hard_score[r] > 0:
        j = int(np.argmax(hard[r]))
        why = "out of range / not whole"
        sc_txt = "HARD"
    else:
        j = int(np.argmax(zs_rep[r]))
        why = f"z={zs_rep[r, j]:.1f}"
        sc_txt = f"{soft_score[r]:.1f}"
    print(f"{r:>4} {sc_txt:>8}  {feat_names[j]:<20} {R_raw[r, j]:>6.1f}  "
          f"{pred_rep[r, j]:>8.1f}  ({why})")

print(json.dumps({"suspects": flag}))
