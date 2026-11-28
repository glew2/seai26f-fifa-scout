"""Step 9: Spot scouting reports whose stats look like a data entry error.

Approach
--------
A data entry error leaves one of two traces:

  A. Impossible values (hard checks), using the ranges seen in fifa1000.csv:
     - text that is not a number;
     - a rating outside 0-99;
     - an age outside 14-50;
     - Weak foot or Skill moves outside 1-5, or not whole numbers;
     - a fractional value in a column that is always a whole number in the
       base data;
     - a missing value.
  B. Values that are possible but do not fit the rest of the player's own
     stats (soft check). FIFA stats are strongly linked. For example, PAC is
     built from Acceleration and Sprint Speed, and GK stats go together.
     For every column, a ridge regression predicts it from all the other
     columns. It is trained on fifa1000.csv. Inputs are clipped to the
     range seen in training, so one wild value does not upset the
     predictions of the other columns. Each residual is divided by a robust
     spread, measured with out-of-fold residuals from 5-fold
     cross-validation. That gives a z-score per cell. A typo such as 7 for
     70, or swapped columns, gives a very large z in the bad column.

Row score = hard-check penalties + the largest cell |z|.
A row is a suspect if it fails a hard check, or if its largest |z| is
above a cutoff. The cutoff is set from the base data, so clean players
rarely reach it. Suspects are ranked by score, at most 10.
"""

import csv
import json
import os

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
AGE = "Age-"
STARS = ["Weak foot", "Skill moves"]
SEED = 0
MAX_OUT = 10
MIN_Z_CUT = 6.0
HARD_PENALTY = 100.0
MISSING_PENALTY = 20.0
FRACTION_PENALTY = 10.0


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path, keep_raw=False):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        raw = [r for r in reader if r and any(c.strip() for c in r)]
    rows = []
    for r in raw:
        r = (r + [""] * len(header))[:len(header)]
        rows.append([to_float(x) for x in r])
    data = np.array(rows, dtype=float).reshape(-1, len(header))
    if keep_raw:
        raw = [[c.strip() for c in (r + [""] * len(header))[:len(header)]] for r in raw]
        return header, data, raw
    return header, data


def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-3, 3, 13)))


def robust_sd(r):
    r = r[~np.isnan(r)]
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    sd = mad if mad > 1e-9 else np.std(r)
    return max(float(sd), 0.5)


def main():
    header, train = load_csv(TRAIN_PATH)
    cols = header
    p = len(cols)
    lo = np.nanmin(train, axis=0)
    hi = np.nanmax(train, axis=0)
    integral = [bool(np.all(np.abs(v[~np.isnan(v)] - np.round(v[~np.isnan(v)])) < 1e-9))
                for v in train.T]

    s_header, s_data, s_raw = load_csv(SUSPECT_PATH, keep_raw=True)
    s_col = {h: i for i, h in enumerate(s_header)}
    n = len(s_data)
    S = np.full((n, p), np.nan)
    present = np.zeros(p, dtype=bool)
    for j, h in enumerate(cols):
        if h in s_col:
            S[:, j] = s_data[:, s_col[h]]
            present[j] = True
    print(f"Base data: {len(train)} players. Suspect reports: {n} rows, {p} columns.")
    for j, h in enumerate(cols):
        if not present[j]:
            print(f"Warning: column {h!r} missing in suspect file.")

    # ---- A. Hard checks ----
    hard = np.zeros(n)
    notes = [[] for _ in range(n)]
    for i in range(n):
        for j, h in enumerate(cols):
            if not present[j]:
                continue
            cell = s_raw[i][s_col[h]]
            v = S[i, j]
            if np.isnan(v):
                if cell not in ("", "?"):
                    hard[i] += HARD_PENALTY
                    notes[i].append(f"{h}='{cell}' not a number")
                else:
                    hard[i] += MISSING_PENALTY
                    notes[i].append(f"{h} missing")
                continue
            if h == AGE:
                bad = v < 14 or v > 50
            elif h in STARS:
                bad = v < 1 or v > 5 or abs(v - round(v)) > 1e-9
            else:
                bad = v < 0 or v > 99
            if bad:
                hard[i] += HARD_PENALTY + min(abs(v - np.clip(v, lo[j], hi[j])), 100.0)
                notes[i].append(f"{h}={v:g} impossible")
            elif integral[j] and abs(v - round(v)) > 1e-9:
                hard[i] += FRACTION_PENALTY
                notes[i].append(f"{h}={v:g} not a whole number")

    # ---- B. Consistency with the player's other stats ----
    kf = KFold(5, shuffle=True, random_state=SEED)
    Xtr = np.clip(train, lo, hi)
    Ss = np.clip(S, lo, hi)
    Z = np.zeros((n, p))
    EXP = np.full((n, p), np.nan)
    train_z = np.zeros((len(train), p))
    for j in range(p):
        others = [k for k in range(p) if k != j]
        y = train[:, j]
        m = ~np.isnan(y)
        Xo, yo = Xtr[m][:, others], y[m]
        oof = np.zeros(len(yo))
        for tr, te in kf.split(Xo):
            oof[te] = make_model().fit(Xo[tr], yo[tr]).predict(Xo[te])
        sd = robust_sd(yo - oof)
        tz = np.zeros(len(train))
        tz[m] = np.abs(yo - oof) / sd
        train_z[:, j] = tz
        model = make_model().fit(Xo, yo)
        pred = model.predict(Ss[:, others])
        EXP[:, j] = pred
        with np.errstate(invalid="ignore"):
            z = np.abs(S[:, j] - pred) / sd
        Z[:, j] = np.where(np.isnan(z), 0.0, z)

    train_max = train_z.max(axis=1)
    z_cut = max(MIN_Z_CUT, float(np.percentile(train_max, 99.5)))
    print(f"Consistency check: in the base data, the largest cell |z| per player has "
          f"median {np.median(train_max):.1f} and 99.5th percentile "
          f"{np.percentile(train_max, 99.5):.1f}. Cutoff used: |z| >= {z_cut:.1f}.")

    maxz = Z.max(axis=1)
    worst = Z.argmax(axis=1)
    score = hard + maxz
    suspect = (hard >= FRACTION_PENALTY) | (maxz >= z_cut)
    order = sorted(np.where(suspect)[0], key=lambda i: (-score[i], i))
    picks = [int(i) for i in order[:MAX_OUT]]

    print(f"\n{int(suspect.sum())} of {n} reports look like data entry errors. "
          f"Most suspicious first:")
    print(f"{'rank':>4} {'row':>4} {'score':>7}  details")
    for rank, i in enumerate(order, 1):
        j = worst[i]
        top = np.argsort(-Z[i])[:3]
        odd = ", ".join(f"{cols[k]}={S[i, k]:g} (expected ~{EXP[i, k]:.0f}, |z| {Z[i, k]:.1f})"
                        for k in top if Z[i, k] >= z_cut / 2)
        detail = "; ".join(notes[i] + ([odd] if odd else []))
        mark = "" if rank <= MAX_OUT else "  (beyond top 10)"
        print(f"{rank:>4} {i:>4} {score[i]:>7.1f}  {detail or cols[j]}{mark}")

    clean = [i for i in range(n) if not suspect[i]]
    if clean:
        print(f"\nThe other {len(clean)} reports look consistent "
              f"(largest |z| {maxz[clean].max():.1f}).")
    if picks:
        i = picks[0]
        j = worst[i]
        reason = notes[i][0] if notes[i] else (f"{cols[j]} = {S[i, j]:g} where his other "
                                               f"stats suggest about {EXP[i, j]:.0f}")
        print(f"\nAnswer: the most likely data entry error is row {i} ({reason}).")
    else:
        print("\nAnswer: no report looks like a data entry error.")

    print(json.dumps({"suspects": picks}))


if __name__ == "__main__":
    main()
