# seai26f-fifa-scout: the Shrinking-Code Project (CSC 491, Fall '26)

## Hypotheses

> **The Timm hypothesis.** Neuro-symbolic systems improve when
> their symbolic half is factored into small reusable structures.
> The ten skills are synonyms: one
> machine (cluster, tree, leaf) wearing ten hats. Hence an LLM, or
> a human, extends a well-factored library with less new code, and
> fewer errors, than a monolithic one.

> **The rival.** The ten skills are ten separate problems. Factoring
> buys nothing: skill i+1 costs about the same whoever writes it,
> and whatever library sits underneath.

**Win conditions.** If new code per step falls as steps go on (and `same`
says the drop is real), the Timm hypothesis wins. If it stays flat, the
rival wins.

## Layout

| Path | What |
|------|------|
| `data/scout1000.csv` | 1,000 random players (seed 42), goals `OVR+` and `Age-` hidden as `?` (what the code reads) |
| `data/fifa1000.csv` | The same players with goals: the label oracle's answers |
| `data/guess_reports.csv`, `stream_reports.csv`, `suspect_reports.csv` | New players (not in the 1,000), goals hidden, for asks 3, 7/12 and 17; `suspect_reports` has 10 rows broken on purpose |
| `truth/` | The new players with goals, and which rows were broken: for `scripts/check.py` only |
| `lib/oracle/` | The label oracle (Python and Lua): the only way code may buy goals, 50 per run |
| `scripts/make_data.py` | Rebuilds all data files from MOOT |
| `docs/requirements.md` | The 20 scout asks, each tagged with a skill |
| `scripts/scout.py` | The 10 steps we build (one ask per skill) and the answer each must print |
| `scripts/run_ladder.py` | Runs treatments t1 to t6 (LLM) |
| `scripts/check.py` | Scores every step's answer against the truth (external metrics) |
| `lib/ezr/` | The course's ezr library (Lua), background for t5 and t6 |
| `treatments/t1` ... `t7` | One folder per treatment, one subfolder per run |
| `results/runs/` | One csv per run: new lines, tokens, time, whether it ran |
| `pilot/` | Try 1 (asks 1 to 8, t1 to t4, 3 runs), kept for the record |
| `v1/` | Try 2 (10 steps, t1 to t6, 3 runs) with goals free to read, kept for the record (tags `exp-*`) |
| `tests/` | Tests |

## Treatments

| # | Who writes skill i+1 | Background code | Told to reuse skills 1..i? |
|--:|----------------------|-----------------|:--:|
| t1 | LLM | plain Python | no |
| t2 | LLM | plain Python | yes |
| t3 | LLM | scikit-learn | no |
| t4 | LLM | scikit-learn | yes |
| t5 | LLM | ezr (Lua 5.1) | no |
| t6 | LLM | ezr (Lua 5.1) | yes |
| t7 | us | our own prior skills | as much as we can |

All LLM runs use Claude Sonnet (`--model sonnet`, which resolves to `claude-sonnet-5-5`).

## Goals cost labels

Course glossary (week 5): "the x columns are cheap observables; the y columns
are verdicts", and active learning means "choosing WHICH rows to label, using
only the free x columns to choose, and counting every label you spend". So the
code never reads `OVR+` or `Age-` directly. It buys them from the label oracle,
`label(i)`, at most 50 different players per program run (ezr's `budget=50`).
In Lua, `tbl.model = oracle.model` wires the same oracle into ezr's own
`TBL:label` hook. Labels used are logged per step, and `check.py` flags any
code that names a file it should not read.

In v1 the goals were free to read, and four steps (1, 4, 7, 10) became plain
sorting. Our checker caught that, so v2 reran everything with labels.

## The 10 steps

We list 20 asks but build 10, one per skill (the lecturer: "20 looks excessive. 10?").
Each step must end by printing its answer as one line of JSON, so
`scripts/check.py` can score it against the true answer.

| Step | Ask | Skill | Scored by |
|--:|---|---|---|
| 1 | 1 Find me unusually good young players | remember | ezr's `wins` of the 10 picks (100 = best player, 0 = median); how many are in the true top 10 |
| 2 | 3 Guess a player's overall rating | guess | average error on 200 new players; % within 3 points |
| 3 | 6 More skill moves, higher rating? | certify | verdict matches our `same` test on the full data |
| 4 | 7 Flag reports worth a look, one at a time | flow | precision and recall against the true top 10% |
| 5 | 9 Why are low-rated players low-rated? | blame | how many of its 3 stats are in the true top 5 |
| 6 | 12 Rule of thumb for a future star | justify | precision and lift of the rule on 200 new players |
| 7 | 14 Best trade-offs, quality vs youth | choose | precision and recall against the true trade-off list |
| 8 | 16 One stat a youngster should work on | fix | rating gain from its advice vs the best possible, by a fixed model |
| 9 | 17 Spot a data entry error | spot | how many of 10 planted errors it catches |
| 10 | 19 Beat picking at random? | race | verdict correct; % of 20 random-labelling runs it beats |

"Best" is ezr's distance to the ideal player (`disty`). `check.py` also scores
a baseline that spends its 50 labels on random players.

## Running the experiment

```bash
python scripts/run_ladder.py --rounds 1-10   # round r = run r of t1..t6, balanced order
python scripts/run_ladder.py --summary       # new lines per step, tokens, time
python scripts/check.py                      # score every answer -> results/external.csv
python scripts/check.py --truth              # show the true answers
```

Reset rule: each step is one fresh `claude -p` call in an empty temp folder,
with no tools, no saved session, no settings files, no CLAUDE.md, no MCP
servers and no skills (`--tools "" --no-session-persistence --setting-sources ""
--strict-mcp-config --disable-slash-commands`). The script warns if a call's
input is bigger than its prompt. Usage limit pauses are logged to
`results/limits.csv`. t3/t4 need `pip install scikit-learn numpy`; t5/t6 need
Lua 5.1 (set `LUA` to the interpreter if it is not on the PATH).

Teammates running rounds on their own machine: see [docs/running-rounds.md](docs/running-rounds.md).

T7 (by hand, plain Python, in `treatments/t7/r1/`) is recorded with the same
columns, commits and tags by `scripts/run_t7.py`:

```bash
python scripts/run_t7.py start 1   # start the clock and show the ask
python scripts/run_t7.py try 1     # run it, record nothing (repeat freely)
python scripts/run_t7.py done 1    # final run: record, commit, tag v2-t7-r1-step1
python scripts/run_t7.py status
```

For T7, new lines for a step are the code lines added to any `.py` file in the
folder since the last recorded step, so shared base methods (in a helper module
or in step 1) count where they are first written.
T7's base is our own week 7 Python ports of ezr (`eg2.py` to `eg6.py`,
`rand.py`, 1,015 code lines), copied in unchanged, so they count in step 1.
Their writing time is an estimate (`done 1 --base-minutes N`); the measured
and estimated parts are kept apart in `treatments/t7/r1/clock.json`.

## Steps and tags

Each finished step is committed and tagged `v2-<treatment>-r<run>-step<n>`,
for example `v2-t2-r1-step3`. New code per step:

```bash
git diff --stat v2-t2-r1-step2..v2-t2-r1-step3 -- treatments/t2/r1
```

v1's tags are `exp-<treatment>-r<run>-step<n>`; the pilot's are `<treatment>-r<run>-step<n>`.

## Demos

Any step runs on its own from its folder, for example:

```bash
cd treatments/t2/r1 && PYTHONPATH=../../../lib/oracle python step3.py
cd treatments/t6/r1 && LUA_PATH="../../../lib/ezr/?.lua;../../../lib/oracle/?.lua;;" lua step3.lua
```

## Statistics

`cohen`, `ks`, `cliffs` and `same` are copied unchanged from the course's
`ezr.lua` (same if cohen <= .35 and cliffs <= .195 and ks <= 1.36), in
`scripts/same.lua` and ported to Python in `scripts/scout.py`. A difference
is reported only when `same` says they differ.

## Tests

```bash
python scripts/make_data.py     # rebuild the data (already committed)
python tests/test_data.py       # data files are as described
python tests/test_check.py      # the scorer gives right answers full marks
python tests/test_oracle.py     # the oracle counts labels and stops at 50
```
