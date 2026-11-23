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
| `data/fifa1000.csv` | 1,000 random players (seed 42), goals `OVR+` and `Age-` |
| `scripts/make_data.py` | Rebuilds the data file from MOOT |
| `docs/requirements.md` | The 20 scout asks, each tagged with a skill |
| `treatments/t1` ... `t7` | One folder per treatment (see below) |
| `tests/` | Tests |

## Treatments

| # | Who writes skill i+1 | Background code | Told to reuse skills 1..i? | Owner | Status |
|--:|----------------------|-----------------|:--:|---|---|
| t1 | LLM | plain Python | no | Grant | done: asks 1-8, 3 runs |
| t2 | LLM | plain Python | yes | Grant | done: asks 1-8, 3 runs |
| t3 | LLM | scikit-learn | no | Arav | to run: asks 1-8, 3 runs |
| t4 | LLM | scikit-learn | yes | Arav | to run: asks 1-8, 3 runs |
| t5 | LLM | ezr | no | | after Nov 23 talk |
| t6 | LLM | ezr | yes | | after Nov 23 talk |
| t7 | us | our own prior skills | as much as we can | | after Nov 23 talk |

All LLM runs use Claude Sonnet (the `sonnet` alias; it resolved to
`claude-sonnet-5-5`). t1 and t2 rows record the alias; later runs record
the exact model name.

## Steps and tags

Each finished step is committed and tagged `<treatment>-r<run>-step<n>`,
for example `t2-r1-step3` (run 1 of treatment t2, step 3). The tag `step0`
marks the empty starting point. New code per step:

```bash
git diff --stat t2-r1-step2..t2-r1-step3 -- treatments/t2/r1
```

## LLM treatments (t1 to t4)

```bash
python scripts/run_ladder.py --treatments t3   # asks 1-8, 3 runs (t1, t2, t3 or t4)
python scripts/run_ladder.py --summary         # mean new lines per step, tokens, cost
python scripts/chart.py                        # results/new_lines_per_step.png
```

Each step is one fresh `claude -p` call in an empty temp folder, with no
tools, no saved session and a one-line system prompt, so no call remembers
another. The LLM sees its earlier steps' code; t2 and t4 are also told to
reuse it. t3 and t4 may use scikit-learn and numpy (`pip install scikit-learn`).
Every step is run, and its output saved next to it as `step<n>.out.txt`.
Results go to `results/ladder_<treatment>.csv`, one file per treatment, so
two people running different treatments never edit the same file.

## Statistics

```bash
lua scripts/same.lua results/ladder_*.csv   # reuse pairs per step, run totals, first vs last step
```

Uses `cohen`, `ks`, `cliffs` and `same` copied unchanged from the course's
`ezr.lua` (defaults: same if cohen <= .35 and cliffs <= .195 and ks <= 1.36).
A difference is reported only when `same` says DIFFERENT.

## Run

```bash
python scripts/make_data.py     # rebuild the data (already committed)
python tests/test_data.py       # run the tests
```

Demos: one command per step, added here as steps are built.
