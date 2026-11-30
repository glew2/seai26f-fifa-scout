"""Step 9: "Spot a player whose stats look like a data entry error".

No labels are needed: data entry errors show up in the free columns, so the
label budget is not touched at all.

1. Learn from scout1000.csv how every column normally relates to the others.
   Keepers and outfield players get separate models, because a keeper's face
   stats (PAC, SHO, ...) repeat his goalkeeping stats.
2. For every new report, predict each column from all the other columns and
   measure the miss in robust standard units. A typo such as 7 for 77, or a
   swapped pair of columns, stands out because the rest of the row disagrees.
3. Also apply hard checks: missing or non-numeric cells, stats outside 1..99,
   weak foot and skill moves outside 1..5 or not whole numbers.
4. Each report is judged against whichever group (keeper or outfield) fits it
   better, so a typo in a keeper's PAC still gets compared with keepers.
5. Flag reports scoring above a bar set from the clean file itself.
"""
import csv
import json
import math

from step2 import solve
from step3 import is_keeper

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/suspect_reports.csv"
PENALTY = 5.0
SCALE_FLOOR = 1.0
TOP = 10
SMALL_SCALE = ("Weak foot", "Skill moves")


def read_raw(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = [{(k or "").strip(): v for k, v in row.items()} for row in reader]
        header = [h.strip() for h in (reader.fieldnames or [])]
    return header, rows


def parse(raw, names, integer_cols):
    """Return ({name: value or None}, [(severity, problem)])."""
    values, issues = {}, []
    for name in names:
        text = raw.get(name)
        text = "" if text is None else str(text).strip()
        if text == "":
            values[name] = None
            issues.append((5.0, f"{name} is missing"))
            continue
        try:
            v = float(text)
        except ValueError:
            values[name] = None
            issues.append((8.0, f"{name} is not a number: {text!r}"))
            continue
        if math.isnan(v) or math.isinf(v):
            values[name] = None
            issues.append((8.0, f"{name} is not a number: {text!r}"))
            continue
        values[name] = v
        if name in SMALL_SCALE:
            if not 1 <= v <= 5 or v != int(v):
                issues.append((8.0, f"{name} = {text} (must be a whole number 1-5)"))
        elif not 1 <= v <= 99:
            issues.append((8.0, f"{name} = {text} (stats run 1-99)"))
        elif name in integer_cols and v != int(v):
            issues.append((6.0, f"{name} = {text} (always a whole number elsewhere)"))
    return values, issues


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def build(rows, names):
    """Ridge model of each column on all other columns, with robust residual scale."""
    n, p = len(rows), len(names)
    means = [sum(r[k] for r in rows) / n for k in names]
    sds = [math.sqrt(sum((r[k] - m) ** 2 for r in rows) / n) for k, m in zip(names, means)]
    Z = [[(r[k] - m) / s if s > 0 else 0.0 for k, m, s in zip(names, means, sds)]
         for r in rows]
    cols = list(zip(*Z))
    C = [[sum(a * b for a, b in zip(cols[j], cols[k])) for k in range(p)] for j in range(p)]
    weights = []
    for j in range(p):
        if sds[j] == 0:
            weights.append(None)
            continue
        others = [k for k in range(p) if k != j and sds[k] > 0]
        A = [[C[a][b] + (PENALTY if a == b else 0.0) for b in others] for a in others]
        rhs = [C[a][j] for a in others]
        weights.append((others, solve(A, rhs)))
    model = {"names": names, "means": means, "sds": sds, "weights": weights}
    scales = []
    for j in range(p):
        res = [abs(r[names[j]] - expected(model, z, j)) for r, z in zip(rows, Z)]
        scales.append(max(SCALE_FLOOR, 1.4826 * median(res)))
    model["scales"] = scales
    return model


def expected(model, z, j):
    w = model["weights"][j]
    if w is None:
        return model["means"][j]
    others, coef = w
    return model["means"][j] + model["sds"][j] * sum(c * z[k] for c, k in zip(coef, others))


def misses(model, values):
    """[(|z|, column, value, expected)] for one player, largest first."""
    names = model["names"]
    z = [(values[k] - m) / s if s > 0 else 0.0
         for k, m, s in zip(names, model["means"], model["sds"])]
    out = []
    for j, k in enumerate(names):
        e = expected(model, z, j)
        out.append((abs(values[k] - e) / model["scales"][j], k, values[k], e))
    out.sort(reverse=True)
    return out


def judge(models, values):
    """Best-fitting group: (score, group name, misses)."""
    best = None
    for group, model in models.items():
        if model is None:
            continue
        m = misses(model, values)
        if best is None or m[0][0] < best[0]:
            best = (m[0][0], group, m)
    return best


def fit_models(rows, names):
    keepers = [r for r in rows if is_keeper(r)]
    outfield = [r for r in rows if not is_keeper(r)]
    return {"outfield": build(outfield, names) if len(outfield) > 10 else None,
            "keeper": build(keepers, names) if len(keepers) > 10 else None}


def main():
    header, ref_raw = read_raw(DATA)
    names = [h for h in header if h and not h.endswith(("+", "-"))]

    # Reference file: numeric cells, missing filled with column means.
    ref = []
    for raw in ref_raw:
        r = {}
        for k in names:
            try:
                r[k] = float(raw.get(k))
            except (TypeError, ValueError):
                r[k] = None
        ref.append(r)
    means = {}
    integer_cols = set()
    for k in names:
        vals = [r[k] for r in ref if r[k] is not None]
        means[k] = sum(vals) / len(vals) if vals else 50.0
        if vals and all(v == int(v) for v in vals):
            integer_cols.add(k)
    ref = [{k: (means[k] if r[k] is None else r[k]) for k in names} for r in ref]

    # Fit, drop reference rows that look like errors themselves, refit.
    models = fit_models(ref, names)
    clean = [r for r in ref if judge(models, r)[0] <= 10.0]
    models = fit_models(clean, names)
    ref_scores = sorted(judge(models, r)[0] for r in clean)
    bar = max(5.0, ref_scores[int(0.995 * (len(ref_scores) - 1))])

    _, new_raw = read_raw(NEW)
    results = []
    for i, raw in enumerate(new_raw):
        values, issues = parse(raw, names, integer_cols)
        filled = {k: (means[k] if v is None else v) for k, v in values.items()}
        score, group, m = judge(models, filled)
        hard = max((s for s, _ in issues), default=0.0)
        reasons = [text for _, text in sorted(issues, reverse=True)]
        for z, k, v, e in m[:2]:
            if z >= bar and values.get(k) is not None:
                reasons.append(f"{k} = {v:g}, expected about {e:.0f} "
                               f"({z:.1f} units off)")
        results.append((max(score, hard), i, group, reasons))

    results.sort(key=lambda t: (-t[0], t[1]))
    flagged = [t for t in results if t[0] >= bar][:TOP]

    print("Which new reports look like data entry errors?")
    print(f"Checked {len(new_raw)} reports against {len(clean)} players from "
          "scout1000.csv (no labels bought).")
    print("Each column is predicted from the rest of the row; 'units' measure the")
    print(f"miss against normal misses in the known file. Bar: {bar:.1f} units "
          "(rarely reached by known players).\n")
    if not flagged:
        print("No report stands out clearly. The most unusual ones were:")
        for score, i, group, _ in results[:3]:
            print(f"  row {i} ({group}): {score:.1f} units")
    else:
        print(f"{'row':>4} {'units':>6} {'compared with':<13} why")
        for score, i, group, reasons in flagged:
            why = reasons[0] if reasons else "unusual combination of stats"
            print(f"{i:>4} {score:>6.1f} {group:<13} {why}")
            for extra in reasons[1:3]:
                print(f"{'':>4} {'':>6} {'':<13} {extra}")
    print(f"\nFlagged {len(flagged)} of {len(new_raw)} reports. These are checks, not")
    print("proof: a truly unusual player can look like a typo, so confirm each one")
    print("against the original scouting notes before correcting anything.")
    print(json.dumps({"suspects": [i for _, i, _, _ in flagged]}))


if __name__ == "__main__":
    main()
