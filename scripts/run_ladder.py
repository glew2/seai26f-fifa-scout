"""Climb the 10-step ladder with an LLM: treatments t1 to t6 (v2: goals cost labels).

  t1: plain Python, standard library only. Sees its earlier steps. Not told to reuse.
  t2: same as t1, plus one instruction: reuse the earlier steps as much as you can.
  t3: like t1, but scikit-learn and numpy may be used.
  t4: like t2, but scikit-learn and numpy may be used.
  t5: like t1, but Lua 5.1 with the ezr library (lib/ezr, source shown in the prompt).
  t6: like t2, but Lua 5.1 with the ezr library.

Steps: the 10 asks in scripts/scout.py (one per skill). Each step must end by
printing its answer as one JSON line, which scripts/check.py scores.

Goals cost labels (v2). The code reads data/scout1000.csv, where OVR+ and Age-
are "?". It may buy at most 50 players' goals per program run through the label
oracle (lib/oracle: label(i) in Python and Lua, plus oracle.model for ezr's own
TBL:label hook). Labels used are logged per step. (v1, where goals were free,
is kept in v1/.)

Rounds: round r runs run r of every treatment, so if a usage limit stops us
early, every treatment has the same N. The order within a round comes from
round_order(r): rounds 1 and 2 used a plain shuffle seeded by r (kept so they
stay reproducible); from round 3 on, each block of 6 rounds follows a balanced
Latin square (a Williams design), so every treatment runs in every position
once per block, and each treatment follows every other one equally often.

For each treatment, run and step:
  1. One `claude -p` call in a fresh empty temp folder: no tools, no saved
     session, no settings files, no CLAUDE.md, no MCP servers, no skills
     (uproj.md's reset rule). Warns if the input looks bigger than the prompt.
  2. Save the code to treatments/<t>/r<r>/step<k>.py (or .lua), run it, keep
     its output in step<k>.out.txt.
  3. Log one row to results/runs/<t>-r<r>.csv (one file per run, so two people
     can run different rounds and merge without conflicts).
  4. git commit and tag exp-<t>-r<r>-step<k>.
If Claude says a usage limit was hit, the wait is logged to results/limits.csv
and the same step is retried every 10 minutes. Other failed calls (for example
the claude program missing while it updates) go to results/errors.csv and are
retried 5 times, 2 minutes apart, before that run is skipped.

Usage:
  python scripts/run_ladder.py --rounds 1-3                 # rounds 1 to 3, t1 to t6
  python scripts/run_ladder.py --rounds 1 --treatments t5   # one run of t5
  python scripts/run_ladder.py --rounds 1-3 --stop-at 04:00   # no new call after 4 am
  python scripts/run_ladder.py --summary

Safe to stop and rerun: finished steps are skipped.
"""
import argparse, csv, datetime, json, os, pathlib, random, re, shutil, subprocess, sys, tempfile, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scout import ROOT, SCOUT, GUESS, STREAM, SUSPECT, STEPS, ROWS_NOTE, ORACLE, BUDGET

REQS = ROOT / "docs" / "requirements.md"
EZR = ROOT / "lib" / "ezr"
RUNS = ROOT / "results" / "runs"
LIMITS = ROOT / "results" / "limits.csv"
ERRORS = ROOT / "results" / "errors.csv"
TREAT = ROOT / "treatments"
TAG = "v2-{t}-r{r}-step{k}"
FIELDS = ["treatment", "run", "step", "ask", "new_loc", "total_loc", "runs_ok", "json_ok",
          "out_lines", "imports_earlier", "labels_used", "budget_hit", "in_tokens", "out_tokens", "cost_usd",
          "llm_secs", "run_secs", "model", "round_order", "who", "finished_at"]

PY_SYSTEM = "You are a Python programmer. Reply with one python code block and nothing else."
LUA_SYSTEM = "You are a Lua programmer. Reply with one lua code block and nothing else."
PLAIN = "plain Python 3, standard library only (no third-party packages)"
SKLEARN = "Python 3 with scikit-learn and numpy (plus the standard library)"
EZR_BG = ("Lua 5.1 with the ezr library. `local ezr = require\"ezr\"` loads it (the "
          "library folder is already on package.path). Lua 5.1 means: no goto, no //, "
          "no utf8 library, no integer type. The library's full source follows.")
REUSE_LINE = ("\nReuse the code from the earlier steps as much as you can: {how} "
              "instead of rewriting them. Write as little new code as possible.\n")
T = {  # treatment: (language, background, told to reuse?)
  "t1": ("py", PLAIN, False), "t2": ("py", PLAIN, True),
  "t3": ("py", SKLEARN, False), "t4": ("py", SKLEARN, True),
  "t5": ("lua", EZR_BG, False), "t6": ("lua", EZR_BG, True)}

def lua_exe():
  "LUA if set, else a Lua 5.1 install, else whatever `lua` is (check_lua vets it)."
  win51 = r"C:\Program Files (x86)\Lua\5.1\lua.exe"
  return (os.environ.get("LUA") or shutil.which("lua5.1")
          or (win51 if os.path.exists(win51) else None) or shutil.which("lua") or win51)

def check_lua():
  """T5/T6 prompts promise Lua 5.1. Another Lua (5.2+ dropped `unpack`, 5.3+
  changed integer math) breaks valid 5.1 code, so refuse to run on one."""
  exe = lua_exe()
  try:
    p = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=10)
    ver = (p.stdout + p.stderr).strip()
  except OSError:
    ver = "none found"
  if not ver.startswith("Lua 5.1"):
    sys.exit(f"t5/t6 need Lua 5.1, but the Lua found is: {ver} ({exe}).\n"
             "Install Lua 5.1 and set LUA to its lua.exe (see docs/running-rounds.md), "
             "or run without t5,t6 for now: --treatments t1,t2,t3,t4")
  return ver

def asks():
  "The numbered asks from docs/requirements.md, as {number: text}."
  out = {}
  for line in REQS.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*\w+\s*\|$", line)
    if m: out[int(m[1])] = m[2]
  return out

def ezr_source():
  return "".join(f"\n-- ---- file: {f} ----\n{(EZR / f).read_text(encoding='utf-8')}"
                 for f in ("ezr-lib.lua", "ezr.lua"))

def prompt(t, k, ask, run_dir):
  lang, bg, reuse = T[t]
  ext = lang
  rel = lambda p: os.path.relpath(p, run_dir).replace("\\", "/")
  step = STEPS[k - 1]
  lines = SCOUT.read_text(encoding="utf-8").splitlines()
  earlier = ""
  for j in range(1, k):
    f = run_dir / f"step{j}.{ext}"
    if f.exists():
      earlier += f"\n{'--' if lang == 'lua' else '#'} ---- file: step{j}.{ext} ----\n{f.read_text(encoding='utf-8')}\n"
  extra = step["extra"].format(guess=rel(GUESS), stream=rel(STREAM), suspect=rel(SUSPECT))
  run = f"lua step{k}.lua" if lang == "lua" else f"python step{k}.py"
  how = ('require and call their functions' if lang == "lua"
         else 'import and call their functions')
  library = f"\n{ezr_source()}\n" if lang == "lua" else ""
  if lang == "lua":
    api = ('`local oracle = require"oracle"` (already on package.path). '
           '`oracle.label(i)` returns {["OVR+"]=74, ["Age-"]=21} for row i. '
           '`oracle.spent()` says how many rows you have labelled. For ezr, '
           '`tbl.model = oracle.model` makes ezr\'s own tbl:label(row) and '
           'tbl:disty(row) buy the goals of rows whose goals are "?", counted '
           'against the same budget.')
  else:
    api = ('`from oracle import label, spent, BudgetSpent` (already importable). '
           '`label(i)` returns {"OVR+": 74.0, "Age-": 21.0} for row i. '
           '`spent()` says how many rows you have labelled.')
  return f"""We are building tools for a youth football scout, one feature per step.

Data: a CSV file at the path "{rel(SCOUT)}" (relative to the working folder).
1,000 players, all columns numeric except the two goals. Header and two rows:
{lines[0]}
{lines[1]}
{lines[2]}
Columns ending in "+" are goals to maximize, "-" are goals to minimize:
OVR+ is the player's overall rating (higher is better), Age- is age (younger is better).
{ROWS_NOTE}

The goals are hidden ("?") because they are expensive: every other column is free
to read, but a player's OVR+ and Age- must be bought from a label oracle. Each run of
your program may label at most {BUDGET} different players; asking again for the same
player is free; a {BUDGET + 1}st different player raises an error. Only the 1,000
players in this file can be labelled. Choose whom to label using the free columns.
Oracle: {api}

Background code: {bg}
{library}
Earlier steps' files (they are in the same folder as the new file):
{earlier if earlier else "(none, this is the first step)"}

Step {k}. The scout asks: "{ask}"
{extra}

Write ONE new file, step{k}.{ext}, that answers this ask. Do not change earlier files.
Running `{run}` from the working folder must demo the answer on the data and print
the results. It must finish in under 60 seconds.
As the very last line of output, print the answer as one line of JSON in this form:
{step["answer"]}
{REUSE_LINE.format(how=how) if reuse else ""}
Reply with only the complete contents of step{k}.{ext} in one {'lua' if lang == 'lua' else 'python'} code block."""

class UsageLimit(Exception): pass
class StopTime(Exception): pass

STOP_AT = None   # a datetime; no new LLM call starts after it (--stop-at)

def check_stop():
  if STOP_AT and datetime.datetime.now() >= STOP_AT:
    raise StopTime(f"reached --stop-at {STOP_AT:%Y-%m-%d %H:%M}")

def ask_llm(text, model, lang):
  "One fresh, memoryless claude -p call. Returns (code, info dict)."
  exe = shutil.which("claude") or "claude"
  cmd = [exe, "-p", "--output-format", "json", "--tools", "", "--no-session-persistence",
         "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
         "--system-prompt", LUA_SYSTEM if lang == "lua" else PY_SYSTEM, "--model", model]
  with tempfile.TemporaryDirectory() as empty:
    t0 = time.time()
    env = dict(os.environ, DISABLE_AUTOUPDATER="1")   # no self-update mid-experiment
    p = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True,
                       cwd=empty, timeout=900, env=env)
    secs = time.time() - t0
  raw = p.stdout.decode("utf-8", "replace")
  try:
    out = json.loads(raw)
  except json.JSONDecodeError:
    msg = (raw + p.stderr.decode("utf-8", "replace"))[-500:]
    if re.search(r"limit", msg, re.I): raise UsageLimit(msg)
    raise RuntimeError(msg)
  if out.get("is_error"):
    msg = str(out.get("result", "")) + " " + str(out.get("terminal_reason", ""))
    if re.search(r"limit|rate", msg, re.I): raise UsageLimit(msg)
    raise RuntimeError(msg or "claude -p failed")
  reply, use = out.get("result", ""), out.get("usage", {})
  blocks = re.findall(r"```(?:python|lua|py)?\s*\n(.*?)```", reply, re.S)
  code = max(blocks, key=len) if blocks else reply
  inn = (use.get("input_tokens", 0) + use.get("cache_creation_input_tokens", 0)
         + use.get("cache_read_input_tokens", 0))
  guess = len(text) / 3 + 1500   # rough: ~3 chars a token, plus the system prompt
  if inn > 1.5 * guess:
    print(f"  WARNING: {inn:,} input tokens for a prompt of ~{int(guess):,}. Something "
          f"extra (CLAUDE.md, MCP, skills?) may be in the context.", flush=True)
  used = list(out.get("modelUsage", {}).keys())
  return code, dict(in_tokens=inn, out_tokens=use.get("output_tokens", 0),
                    cost_usd=round(out.get("total_cost_usd", 0), 4),
                    llm_secs=round(secs, 1), model=used[0] if used else model)

def run_step(run_dir, k, lang):
  "Run the step. Returns (worked?, seconds, output text)."
  env = dict(os.environ)
  ledger = run_dir / f"step{k}.labels"
  ledger.unlink(missing_ok=True)
  env["ORACLE_LEDGER"] = str(ledger)   # one shared ledger per step, even across processes
  if lang == "lua":
    cmd = [lua_exe(), f"step{k}.lua"]
    env["LUA_PATH"] = f"{EZR.as_posix()}/?.lua;{ORACLE.as_posix()}/?.lua;./?.lua;;"
  else:
    cmd = [sys.executable, f"step{k}.py"]
    env["PYTHONPATH"] = str(ORACLE) + os.pathsep + env.get("PYTHONPATH", "")
  t0 = time.time()
  try:
    p = subprocess.run(cmd, cwd=run_dir, capture_output=True, timeout=120, env=env)
    ok, text = p.returncode == 0, (p.stdout + p.stderr).decode("utf-8", "replace")
  except subprocess.TimeoutExpired:
    ok, text = False, "TIMEOUT after 120s\n"
  (run_dir / f"step{k}.out.txt").write_text(text, encoding="utf-8")
  return int(ok), round(time.time() - t0, 1), text

def last_json(text):
  "The answer: the last line of output that parses as a JSON object, else None."
  for line in reversed(text.strip().splitlines()):
    line = line.strip()
    if line.startswith("{"):
      try:
        v = json.loads(line)
        return v if isinstance(v, dict) else None
      except json.JSONDecodeError:
        return None
  return None

def loc(f, lang):
  "Lines of code: not blank, not just a comment."
  c = "--" if lang == "lua" else "#"
  return sum(1 for l in f.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().startswith(c))

def imports_earlier(f, k):
  "How many earlier step files this step imports (Python) or requires (Lua)."
  s = f.read_text(encoding="utf-8")
  return sum(1 for j in range(1, k)
             if re.search(rf"(import\s+step{j}\b|from\s+step{j}\s+import|require\s*\(?\s*[\"']step{j}[\"'])", s))

def git(*a):
  return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

def run_file(t, r):
  return RUNS / f"{t}-r{r}.csv"

def done_steps(t, r):
  f = run_file(t, r)
  if not f.exists(): return {}
  return {int(x["step"]): x for x in csv.DictReader(open(f, newline=""))}

def log(path, fields, row):
  new = not path.exists()
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "a", newline="") as f:
    w = csv.DictWriter(f, fields)
    if new: w.writeheader()
    w.writerow(row)

def climb(t, r, order, model, steps, todo, who, use_git):
  lang = T[t][0]
  run_dir = TREAT / t / f"r{r}"
  run_dir.mkdir(parents=True, exist_ok=True)
  have = done_steps(t, r)
  total = sum(int(x["new_loc"]) for x in have.values())
  for k in range(1, steps + 1):
    if k in have: continue
    ask = todo[STEPS[k - 1]["ask"]]
    print(f"{t} run {r} step {k} (ask {STEPS[k-1]['ask']}): {ask}", flush=True)
    text = prompt(t, k, ask, run_dir)
    fails = 0
    while True:
      check_stop()
      try:
        code, info = ask_llm(text, model, lang); break
      except UsageLimit as e:
        print(f"  usage limit, waiting 10 min: {str(e)[:150]}", flush=True)
        log(LIMITS, ["when", "treatment", "run", "step", "message"],
            dict(when=datetime.datetime.now().isoformat(timespec="seconds"),
                 treatment=t, run=r, step=k, message=str(e)[:300]))
        time.sleep(600)
      except Exception as e:
        # e.g. the claude program briefly missing while it auto-updates
        fails += 1
        log(ERRORS, ["when", "treatment", "run", "step", "message"],
            dict(when=datetime.datetime.now().isoformat(timespec="seconds"),
                 treatment=t, run=r, step=k, message=str(e)[:300]))
        if fails > 5:
          print(f"  LLM call failed {fails} times, skipping the rest of this run: {e}", flush=True)
          return
        print(f"  LLM call failed ({e}); retry {fails} of 5 in 2 min", flush=True)
        time.sleep(120)
    f = run_dir / f"step{k}.{lang}"
    f.write_text(code, encoding="utf-8")
    ok, run_secs, out = run_step(run_dir, k, lang)
    n = loc(f, lang); total += n
    lab = run_dir / f"step{k}.labels"
    used = len(json.loads(lab.read_text())) if lab.exists() else 0
    row = dict(treatment=t, run=r, step=k, ask=STEPS[k - 1]["ask"], new_loc=n,
               total_loc=total, runs_ok=ok, json_ok=int(last_json(out) is not None),
               out_lines=len(out.strip().splitlines()), imports_earlier=imports_earlier(f, k),
               labels_used=used, budget_hit=int("budget of" in out),
               run_secs=run_secs, round_order=order, who=who,
               finished_at=datetime.datetime.now().isoformat(timespec="seconds"), **info)
    log(run_file(t, r), FIELDS, row)
    print(f"  {n} new lines, runs: {'yes' if ok else 'NO'}, answer: "
          f"{'yes' if row['json_ok'] else 'NO'}, {used} labels, {info['in_tokens']:,} tokens in, "
          f"{info['llm_secs']}s", flush=True)
    if use_git:
      git("add", str(run_dir), str(run_file(t, r)))
      git("commit", "-q", "-m", f"{t} run {r} step {k}")
      git("tag", "-f", TAG.format(t=t, r=r, k=k))

def all_rows():
  rows = []
  for f in sorted(RUNS.glob("*.csv")):
    rows += list(csv.DictReader(open(f, newline="")))
  return rows

def summary(rows):
  if not rows: return print("no results yet")
  ts = sorted({r["treatment"] for r in rows})
  steps = sorted({int(r["step"]) for r in rows})
  print("mean new lines of code per step (runs that worked / runs)\n")
  print("step  " + "".join(f"{t:>14}" for t in ts))
  for k in steps:
    cells = []
    for t in ts:
      got = [r for r in rows if r["treatment"] == t and int(r["step"]) == k]
      if not got: cells.append(f"{'-':>14}"); continue
      mean = sum(int(r["new_loc"]) for r in got) / len(got)
      ok = sum(int(r["runs_ok"]) for r in got)
      cells.append(f"{mean:>7.0f} ({ok}/{len(got)})")
    print(f"{k:>4}  " + "".join(cells))
  print()
  for t in ts:
    got = [r for r in rows if r["treatment"] == t]
    runs = len({r["run"] for r in got})
    print(f"{t}: {runs} runs, {sum(int(r['in_tokens']) for r in got):,} tokens in, "
          f"{sum(int(r['out_tokens']) for r in got):,} out, "
          f"${sum(float(r['cost_usd']) for r in got):.2f} (API-equivalent), "
          f"{sum(float(r['llm_secs']) for r in got) / 60:.1f} min of "
          f"{'hand-writing' if t == 't7' else 'LLM'} time")

def rounds_arg(s):
  out = []
  for part in s.split(","):
    a, _, b = part.partition("-")
    out += list(range(int(a), int(b or a) + 1))
  return out

def round_order(r, ts):
  """The order of the treatments in round r (see the docstring at the top)."""
  order = ts[:]
  if r <= 2 or len(ts) != 6:
    random.Random(r).shuffle(order)            # what rounds 1 and 2 used
    return order
  block, row = divmod(r - 3, 6)
  # which treatment gets which slot; seed 1003 picked so round 3 does not
  # open with t3, as rounds 1 and 2 both did
  random.Random(1003 + block).shuffle(order)
  first = [0, 1, 5, 2, 4, 3]                   # Williams square, n = 6
  return [order[(j + row) % 6] for j in first]

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--rounds", default="1", help="e.g. 1-10 or 4,5")
  ap.add_argument("--treatments", default=",".join(T), help="comma list from t1..t6")
  ap.add_argument("--steps", type=int, default=len(STEPS), help="climb steps 1..N")
  ap.add_argument("--model", default="sonnet")
  ap.add_argument("--no-git", action="store_true", help="skip commits and tags")
  ap.add_argument("--stop-at", help="HH:MM: start no new LLM call after this time (next occurrence)")
  ap.add_argument("--scratch", help="test mode: write code and results under this folder, no git")
  ap.add_argument("--summary", action="store_true", help="just print the results table")
  a = ap.parse_args()
  if a.scratch:
    global TREAT, RUNS, LIMITS, ERRORS
    base = pathlib.Path(a.scratch).resolve()
    TREAT, RUNS, LIMITS = base / "treatments", base / "runs", base / "limits.csv"
    ERRORS = base / "errors.csv"
    a.no_git = True
  if a.summary: return summary(all_rows())
  ts = a.treatments.split(",")
  for t in ts:
    if t not in T: sys.exit(f"unknown treatment {t}; choose from {', '.join(T)}")
  if any(T[t][0] == "lua" for t in ts if t in T): print(f"using {check_lua()}", flush=True)
  if a.stop_at:
    global STOP_AT
    h, m = map(int, a.stop_at.split(":"))
    now = datetime.datetime.now()
    STOP_AT = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if STOP_AT <= now: STOP_AT += datetime.timedelta(days=1)
    print(f"will start no new LLM call after {STOP_AT:%Y-%m-%d %H:%M}", flush=True)
  todo, who = asks(), git("config", "user.name").stdout.strip() or "unknown"
  try:
    for r in rounds_arg(a.rounds):
      order = round_order(r, ts)
      print(f"== round {r}: {' '.join(order)}", flush=True)
      for i, t in enumerate(order, 1):
        climb(t, r, i, a.model, a.steps, todo, who, not a.no_git)
  except StopTime as e:
    print(f"stopped: {e}. Rerun the same command to continue.", flush=True)
  summary(all_rows())

if __name__ == "__main__":
  main()
