"""Checks the data file is what the README says. Run: python tests/test_data.py"""
import csv, pathlib

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "fifa1000.csv"

def test_data():
  rows = list(csv.reader(open(DATA)))
  head, body = rows[0], rows[1:]
  assert len(body) == 1000, f"expected 1000 rows, got {len(body)}"
  goals = [c for c in head if c[-1] in "+-"]
  assert goals == ["OVR+", "Age-"], f"unexpected goals {goals}"
  assert "Rank" not in head and "Name" not in head, "leaky or empty column kept"
  assert all(len(r) == len(head) for r in body), "ragged rows"
  for r in body:
    [float(x) for x in r]  # every cell is a number

def test_new_reports():
  "The three files of new players: right sizes, OVR+ hidden in guess_reports, 10 planted."
  import json
  d = DATA.parent
  for name, n in (("guess_reports.csv", 200), ("stream_reports.csv", 200), ("suspect_reports.csv", 100)):
    rows = list(csv.reader(open(d / name)))
    assert len(rows) == n + 1, f"{name}: expected {n} rows"
  guess = list(csv.DictReader(open(d / "guess_reports.csv")))
  assert all(r["OVR+"] == "?" for r in guess), "OVR+ must be hidden"
  planted = json.loads((d.parent / "scripts" / "planted.json").read_text())
  assert len(planted) == 10

if __name__ == "__main__":
  test_data()
  test_new_reports()
  print("failures: 0")
