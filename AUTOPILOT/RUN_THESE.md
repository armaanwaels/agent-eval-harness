# Run these: steps only Armaan can do

The daily runs have no API keys, no GPU and no human labels. Every step that needs a GPU, a post-training run or human labels is listed here as exact commands with the files it should produce. Run them, commit the result files to `autopilot`, and the next run picks them up.

Since Nov 26, 2026, steps that only need a model API (agent runs, judge runs) are not yours any more. They run in a GitHub Actions workflow that uses the repository secrets, under a 100 US dollar budget tracked in `results/SPEND.md`. The workflow is `.github/workflows/model-run.yml` (slice 27a, added Jan 2, 2027); a daily run starts it by pushing a request file, and you do not have to do anything for it. See "Automated model runs" in `PLAN.md`.

Never paste a key into this repository or into a chat. Set keys as environment variables in your own shell.

## Ready to run now

### 1. Wikipedia snapshot for 4 energy tasks (added Dec 3, 2026, slice 6a)

Needs: network access to en.wikipedia.org, Python 3.11 or newer, about 2 minutes. No key.

The tasks t13-germany-coal, t14-uk-coal, t25-capacity-factor and t28-iceland need Wikipedia. This fetches the 7 pages they use (listed in `SNAPSHOT_TITLES` in `src/agent_eval_harness/wikipedia.py`) once, so those tasks can run offline like the other 28.

```
git checkout autopilot
git pull
python -m pip install -e ".[test]"
python scripts/snapshot_wikipedia.py
python -m pytest
git add data/wikipedia
git commit -m "Wikipedia snapshot for t13, t14, t25 and t28"
git push origin autopilot
```

Expected output of the script: one line per page with its revision id, then `wrote 7 pages and SHA256SUMS to .../data/wikipedia, retrieved <today>`, then the licence the API states. Exit code 0.

Expected files in `data/wikipedia/`:

- `Capacity_factor.json`
- `Energiewende.json`
- `Energy_in_Iceland.json`
- `Energy_in_the_United_Kingdom.json`
- `Geothermal_power_in_Iceland.json`
- `Nuclear_power_in_Germany.json`
- `Ratcliffe-on-Soar_Power_Station.json`
- `SHA256SUMS`

If Wikipedia redirects a title, the file is named after the page it lands on and the title asked for is kept inside the file. That is fine.

If the script prints `error:` and exits 1, nothing was written. Copy the error line into `AUTOPILOT/NOTES.md` and commit that instead; the next run fixes the title list. Do not edit the page files by hand: the loader checks every file against `SHA256SUMS`.

Before you commit, read the licence line the script prints. Each page file keeps its URL, revision id and that licence, which is the credit the text needs.

### 2. Optional: see the tests pass

On any machine with Python 3.11 or newer:

```
git checkout autopilot
python -m pip install -e ".[test]"
python -m pytest
```

Expected output: all tests pass. No files are produced.

### 3. Optional: run the tests in a container with no network (added Dec 15, 2026, slice 17a)

Needs: Docker, network for the build step only, about 5 minutes. No key. Not blocking anything.

Not run by the autopilot: the cloud run has the Docker client but no Docker daemon, so these commands are untested.

Why: the agent process of slice 17a (`src/agent_eval_harness/agent_process.py`) blocks the network only inside Python and runs as the same user as the grader. In this container the network is off for every program, the source tree is read-only and the tests run as an ordinary user. It shows that the suite, including `tests/test_agent_process.py`, does not depend on the network or on writing to the source tree.

What it does not do: the grader and the agent process still share this one container, so the agent can still read the vault inside it. Putting only the agent in its own container is a larger change and is not planned yet. If you want it, say so in `AUTOPILOT/NOTES.md`.

```
git checkout autopilot
git pull
printf 'FROM python:3.11-slim\nWORKDIR /src\nCOPY . .\nRUN pip install --no-cache-dir -e ".[test]"\n' > /tmp/aeh.Dockerfile
docker build -t aeh-tests -f /tmp/aeh.Dockerfile .
docker run --rm --network none --read-only --tmpfs /tmp --user 1000:1000 aeh-tests python -m pytest -q -p no:cacheprovider
```

Expected output: the last line says `passed` with no failures and no errors. No files are produced and there is nothing to commit. If anything fails, copy the last 30 lines of the output into `AUTOPILOT/NOTES.md` and commit that; the next run looks at it.

### 4. Label a sample of answers by hand (added Dec 27, 2026, slice 25). Not ready yet

Needs: about an hour, a spreadsheet program or a text editor, Python 3.11 or newer. No key, no network.

Wait for this: the sample needs answers from a model agent, and none exist yet. The model-run workflow (slice 27a) will commit the first agent transcript file under `runs/`, and a daily run after that will commit `labels/sample_v1.json` and the blank sheet `labels/human_v1.csv` and say so in `LOG.md`. Start only when both files are on `autopilot`. If you want to make them yourself, this is the command the daily run will use (the transcript file name will be in the log):

```
python -m agent_eval_harness label-sample --split splits/v1.json --side train --transcripts runs/<agent transcript>.jsonl --n 40 --seed 0 --out labels/sample_v1.json --sheet labels/human_v1.csv
```

How many rows to expect: the train side has 20 tasks, and 18 of them run offline until the Wikipedia snapshot (step 1) is committed, so one agent's transcript file gives at most 18 answers. The daily run will draw from two agents' files when they exist, giving up to 36 rows. Below 30 scored rows the result is marked `small_sample`.

Label blind: if a judge label file (`labels/judge_*.json`) is already on the branch, do not open it until you have finished.

1. Print the rubric the judge uses, and keep it open while you label:

   ```
   git checkout autopilot
   git pull
   python -m pip install -e ".[test]"
   python -c "from agent_eval_harness.judge import RELEVANCE_RUBRIC; print(RELEVANCE_RUBRIC)"
   ```

2. Open `labels/human_v1.csv`. For each row, read `question`, `reference` and `answer`, and write a whole number from 1 to 5 in `score`. Leave `score` blank to skip a row you cannot judge. `note` is for your own comments and is not read.
3. Change nothing in the `item_id`, `task_id`, `question`, `reference` or `answer` columns, and do not add or delete rows. You may sort the rows. Save as CSV (UTF-8). A byte order mark and Windows line ends are fine.
4. Check the sheet reads. This prints how many rows you scored, or one error line that names the row:

   ```
   python -c "from agent_eval_harness.calibration import read_sample, read_human_labels; s = read_sample('labels/sample_v1.json'); h = read_human_labels('labels/human_v1.csv', s); print(sum(v is not None for v in h.values()), 'of', len(h), 'scored')"
   ```

5. Commit:

   ```
   git add labels/human_v1.csv
   git commit -m "Human relevance labels for labels/sample_v1.json"
   git push origin autopilot
   ```

Expected file: `labels/human_v1.csv`, the same rows as before with `score` filled in. Nothing else changes.

After that, nothing more is yours: the judge labels come from the model-run workflow, and a daily run runs `calibrate` and commits `results/judge_calibration.json`.

### 5. Optional: check the price file, and add an OpenAI price (added Dec 29, 2026, slice 27)

Needs: a browser, about 5 minutes. No key. Not blocking: the first model run can use the Anthropic model that is already in the file.

A daily run filled in one model, `claude-haiku-5-5`, from the vendor's price page. The budget guard of slice 27d uses these numbers, so a wrong price means a wrong spend total.

1. Open https://platform.claude.com/docs/en/about-claude/pricing and compare the two Claude Haiku 5.5 rows with the two tiers in `config/prices.yaml`. If they match, change `read_by` to your name and `read_on` to today.
2. If you want runs on an OpenAI model too, add an entry with `backend: openai` and the exact API model name. Copy the standard (not batch) prices from OpenAI's own price page. Leave a price the page does not give as `null`; the budget guard refuses to run a model while any of its four prices is `null`. The daily run left OpenAI out because it could not read a page that set the standard price apart from the batch price.
3. Check that the file reads. This prints one line per model, or an error that names the entry:

   ```
   git checkout autopilot
   git pull
   python -m pip install -e ".[test]"
   python -c "from agent_eval_harness.usage import read_prices; [print(*k, v.read_on, v.read_by) for k, v in read_prices('config/prices.yaml').items()]"
   ```

4. Commit:

   ```
   git add config/prices.yaml
   git commit -m "Prices checked against the vendor pages"
   git push origin autopilot
   ```

Expected file: `config/prices.yaml`, changed. Nothing else.

## Coming, with the slice that will add the exact commands

Each entry below is a placeholder. It becomes a real entry, with commands and expected output files, when its slice is done. Do not run anything from this table.

| Step | Needs | Added by slice | Output files it will produce |
|---|---|---|---|
| Enable the CI workflow if a run could not push it | GitHub web or your laptop | 32 | `.github/workflows/ci.yml` |
| Baseline run of a small open model on the held-out split | GPU or a hosted endpoint | 34 | `results/heldout_before.jsonl` |
| Post-training run on the exported failures | GPU | 34 | adapter weights (not committed), `results/train_log.json` |
| Held-out run after post-training | GPU or a hosted endpoint | 34 | `results/heldout_after.jsonl` |

## Choices that are yours, with the default the runs will use

You do not need to answer these. The runs go ahead with the default, and you can change it later by editing this section.

1. The 4 imported tasks that need live Wikipedia. Default: keep them in the task file and leave them out of every offline run until you commit the snapshot from step 1 above. Once it is committed, they run offline with the other 28.
2. Which small open model to post-train. Default: the scripts take the model name as an argument and name none.
3. Which model backends to support. Default: the Anthropic API and any OpenAI-compatible endpoint.
