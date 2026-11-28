"""Checks the data files are what the README says. Run: python tests/test_data.py"""
import csv, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, TRUTH = ROOT / "data", ROOT / "truth"

def rows(path):
  return list(csv.reader(open(path)))

def test_data():
  r = rows(DATA / "fifa1000.csv")
  head, body = r[0], r[1:]
  assert len(body) == 1000, f"expected 1000 rows, got {len(body)}"
  goals = [c for c in head if c[-1] in "+-"]
  assert goals == ["OVR+", "Age-"], f"unexpected goals {goals}"
  assert "Rank" not in head and "Name" not in head, "leaky or empty column kept"
  assert all(len(x) == len(head) for x in body), "ragged rows"
  for x in body:
    [float(v) for v in x]  # every cell is a number

def test_goals_hidden():
  "Every file the generated code reads shows '?' for both goals."
  for name, n in (("scout1000.csv", 1000), ("guess_reports.csv", 200),
                  ("stream_reports.csv", 200), ("suspect_reports.csv", 100)):
    got = list(csv.DictReader(open(DATA / name)))
    assert len(got) == n, f"{name}: expected {n} rows"
    assert all(x["OVR+"] == "?" and x["Age-"] == "?" for x in got), f"{name}: goals not hidden"

def test_hidden_matches_truth():
  "Hiding the goals changed nothing else."
  pairs = [(DATA / "scout1000.csv", DATA / "fifa1000.csv")] + [
    (DATA / n, TRUTH / n) for n in ("guess_reports.csv", "stream_reports.csv", "suspect_reports.csv")]
  for hidden, true in pairs:
    for a, b in zip(rows(hidden), rows(true)):
      assert [v for v in a if v != "?"] == [v for v, w in zip(b, a) if w != "?"], hidden.name
  assert len(json.loads((TRUTH / "planted.json").read_text())) == 10

if __name__ == "__main__":
  test_data(); test_goals_hidden(); test_hidden_matches_truth()
  print("failures: 0")
