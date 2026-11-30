import csv, json
from pathlib import Path
from eg2 import Tbl, thing
from oracle import label as _ora

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCOUT = ROOT / "data" / "scout1000.csv"

def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if r: yield [thing(s) for s in r]

def scout():
    rows = list(_read(SCOUT))
    tbl = Tbl([rows[0]])
    for r in rows[1:]: tbl.add(r)
    xi = {tuple(r[c.at] for c in tbl.cols.x): i for i, r in enumerate(tbl.rows)}
    def model(xs, ny):
        i = xi.get(tuple(xs))
        if i is None: return [50.0] * ny
        g = _ora(i)
        return [g[c.name] for c in tbl.cols.y]
    tbl.model = model
    return tbl

def idx(tbl):
    return {id(r): i for i, r in enumerate(tbl.rows)}

def load(path):
    return list(_read(path))

def answer(obj):
    print(json.dumps(obj))
