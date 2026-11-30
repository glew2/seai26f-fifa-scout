import base

tbl = base.scout()
data = base.load(base.ROOT / "data" / "suspect_reports.csv")[1:]
scores = []
for i, r in enumerate(data):
    z = sum(abs(r[c.at] - c.mu) / (c.div() + 1e-32) for c in tbl.cols.x if r[c.at] != "?")
    scores.append((z, i))
scores.sort(reverse=True)
suspects = [i for _, i in scores[:10]]
for z, i in scores[:10]: print(f"  row {i}: z-total={z:.1f}")
base.answer({"suspects": suspects})
