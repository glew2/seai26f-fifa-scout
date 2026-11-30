"""Step 9: spot players whose stats look like a data entry error.

A player's stats are closely linked, so each one can be estimated from the
others. A report is suspicious when an entry is impossible (out of range, not a
number, a fraction where only whole numbers occur) or lands far from what the
player's other stats suggest.

The links are learned from the 1,000 known players, separately for goalkeepers
and outfield players. Only free columns are used, so no labels are bought.
"""
import csv
import json
import statistics

POOL = "../../../data/scout1000.csv"
REPORTS = "../../../data/suspect_reports.csv"
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STARS = {"Weak foot", "Skill moves"}
ROLE_COLS = ["Standing Tackle", "Sliding Tackle", "Finishing", "Def Awareness",
             "Positioning"]
RIDGE = {False: 0.003, True: 0.10}   # keyed by "is a goalkeeper"
FOLDS = 5
CUT_SHARE = 0.99     # report scores above this share of known players
HARD = 1000.0        # added for each impossible entry
LIMIT = 10


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def number(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if v - v == 0 else None   # rejects nan and infinity


def limits(name):
    return (1, 5) if name in STARS else (1, 99)


def usable(row, name):
    """The entry as a number, or None if missing or impossible."""
    v = number(row.get(name))
    low, high = limits(name)
    return v if v is not None and low <= v <= high else None


def is_keeper(row):
    # The median of several stats, so that one wrong entry cannot change the role.
    values = [v for v in (usable(row, n) for n in ROLE_COLS) if v is not None]
    return bool(values) and statistics.median(values) < 30


def invert(a):
    n = len(a)
    m = [a[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        pivot = m[c][c]
        m[c] = [v / pivot for v in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]
                m[r] = [v - f * u for v, u in zip(m[r], m[c])]
    return [row[n:] for row in m]


def fit(rows, names, ridge):
    """Learn how each column follows from all the others (via one inverse)."""
    means, sds, cols = [], [], []
    for n in names:
        values = [usable(r, n) for r in rows]
        known = [v for v in values if v is not None]
        mean = statistics.fmean(known) if known else 50.0
        sd = (statistics.pstdev(known) if known else 0.0) or 1.0
        means.append(mean)
        sds.append(sd)
        cols.append([0.0 if v is None else (v - mean) / sd for v in values])
    d, count = len(names), len(rows)
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            c = sum(p * q for p, q in zip(cols[i], cols[j])) / count
            cov[i][j] = cov[j][i] = c + (ridge if i == j else 0.0)
    return means, sds, invert(cov)


def residuals(model, row, names):
    """Entry minus its estimate from the other columns (None if unusable)."""
    means, sds, precision = model
    values = [usable(row, n) for n in names]
    z = [0.0 if v is None else (v - m) / s for v, m, s in zip(values, means, sds)]
    out = []
    for j, v in enumerate(values):
        if v is None:
            out.append(None)
        else:
            pull = sum(p * q for p, q in zip(precision[j], z))
            out.append(pull / precision[j][j] * sds[j])
    return out


def learn(rows, names, ridge):
    """Final model, typical miss per column, and cross-validated residuals."""
    held_out = [None] * len(rows)
    for fold in range(FOLDS):
        model = fit([r for i, r in enumerate(rows) if i % FOLDS != fold], names, ridge)
        for i in range(fold, len(rows), FOLDS):
            held_out[i] = residuals(model, rows[i], names)
    scales = []
    for j, name in enumerate(names):
        sizes = sorted(abs(r[j]) for r in held_out if r[j] is not None)
        wide = sizes[int(0.95 * (len(sizes) - 1))] / 1.96 if sizes else 10.0
        scales.append(max(wide, 0.5 if name in STARS else 1.0))
    return fit(rows, names, ridge), scales, held_out


def worst(res, scales):
    """(size in typical misses, column index) of the most surprising entry."""
    return max(((abs(r) / s, j) for j, (r, s) in enumerate(zip(res, scales))
                if r is not None), default=(0.0, None))


def impossible(row, names, whole):
    problems = []
    for n in names:
        text = (row.get(n) or "").strip()
        if text in ("", "?"):
            continue
        v = number(text)
        low, high = limits(n)
        if v is None:
            problems.append(f"{n} is '{text}', not a number")
        elif not low <= v <= high:
            problems.append(f"{n} = {text}, outside {low} to {high}")
        elif n in whole and v != int(v):
            problems.append(f"{n} = {text}, but should be a whole number")
    return problems


def main():
    pool, reports = read(POOL), read(REPORTS)
    columns = [n for n in pool[0] if not n.endswith(("+", "-"))]
    groups = {}
    for keeper in (False, True):
        rows = [r for r in pool if is_keeper(r) == keeper]
        if len(rows) < 2 * FOLDS:
            rows = pool
        # Outfield players' goalkeeping numbers are not linked to their skills.
        names = columns if keeper else [n for n in columns if n not in GK_COLS]
        whole = set()
        for n in columns:
            values = [v for v in (usable(r, n) for r in rows) if v is not None]
            if values and all(v == int(v) for v in values):
                whole.add(n)
        groups[keeper] = (names, whole) + learn(rows, names, RIDGE[keeper])

    known_scores = sorted(worst(res, g[3])[0] for g in groups.values() for res in g[4])
    cut = known_scores[int(CUT_SHARE * (len(known_scores) - 1))]

    found = []
    for i, row in enumerate(reports):
        keeper = is_keeper(row)
        names, whole, model, scales, _ = groups[keeper]
        res = residuals(model, row, names)
        size, j = worst(res, scales)
        reasons = impossible(row, columns, whole)
        score = size + HARD * len(reasons)
        if j is not None and size > cut:
            entry = usable(row, names[j])
            reasons.append(f"{names[j]} = {entry:g}, other stats suggest about "
                           f"{entry - res[j]:.0f} ({size:.1f} typical misses)")
        if reasons:
            found.append((score, i, keeper, reasons))
    found.sort(key=lambda f: (-f[0], f[1]))
    top = found[:LIMIT]

    print("Ask: spot players whose stats look like a data entry error.\n")
    print(f"Checked {len(reports)} reports against patterns in {len(pool)} known "
          "players. No labels were needed.")
    print(f"A stat is flagged as odd if it is more than {cut:.1f} typical misses from")
    print(f"its estimate (only about {1 - CUT_SHARE:.0%} of known players go that far).\n")
    if top:
        print("Most suspicious first:")
        for rank, (_, i, keeper, reasons) in enumerate(top, 1):
            kind = "goalkeeper" if keeper else "outfield"
            print(f"{rank:>3}. row {i} ({kind})")
            for reason in reasons[:4]:
                print(f"       {reason}")
    else:
        print("No report looks like a data entry error.")
    if len(found) > LIMIT:
        print(f"\n{len(found) - LIMIT} more reports were flagged but not listed.")
    print("\nThese are prompts to check the original report, not proof of a mistake:")
    print("an unusual player can look the same, and small typos can go unnoticed.")
    print("One wrong entry may also make a related stat look odd.")
    print(json.dumps({"suspects": [f[1] for f in top]}))


if __name__ == "__main__":
    main()
