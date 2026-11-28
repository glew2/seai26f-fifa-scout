"""The label oracle: the only way generated code may learn a player's goals.

  from oracle import label, spent, BUDGET
  label(i)  -> {"OVR+": 74.0, "Age-": 21.0} for row i of data/scout1000.csv
               (rows count from 0). Asking again for the same row is free.
               Asking for a 51st different row raises BudgetSpent.
  spent()   -> how many different rows have been labelled so far.

Goals cost money (course glossary, week 5: "you get fifty, ever"), so every
program run gets BUDGET = 50 labels, as in ezr (budget=50, check=5).
Each new label is written to a ledger: the file named by the ORACLE_LEDGER
environment variable (set by scripts/run_ladder.py), else <script>.labels.
The ledger is also READ at start, so a program that launches another program
(for example an earlier step as a subprocess) shares the same 50 labels
instead of getting 50 more.
"""
import csv, json, os, pathlib, sys

BUDGET = 50
_TRUTH = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "fifa1000.csv"
_rows, _seen = None, {}

class BudgetSpent(Exception):
  pass

def _load():
  global _rows
  if _rows is None:
    with open(_TRUTH, newline="") as f:
      _rows = [(float(r["OVR+"]), float(r["Age-"])) for r in csv.DictReader(f)]
  return _rows

def _ledger():
  return pathlib.Path(os.environ.get("ORACLE_LEDGER")
                      or f"{pathlib.Path(sys.argv[0] or 'run').stem}.labels")

def _sync():
  "Pick up labels another process in this run already bought."
  try:
    for i in json.loads(_ledger().read_text()):
      if i not in _seen: _seen[i] = _load()[i]
  except (OSError, ValueError):
    pass

def _record():
  try:
    _ledger().write_text(json.dumps(sorted(_seen)))
  except OSError:
    pass

def label(i):
  "Buy row i's goals. Free if already bought."
  i = int(i)
  rows = _load()
  if not 0 <= i < len(rows):
    raise IndexError(f"no row {i} in scout1000.csv")
  if i not in _seen:
    _sync()
  if i not in _seen:
    if len(_seen) >= BUDGET:
      raise BudgetSpent(f"label budget of {BUDGET} spent")
    _seen[i] = rows[i]
    _record()
  ovr, age = _seen[i]
  return {"OVR+": ovr, "Age-": age}

def spent():
  return len(_seen)
