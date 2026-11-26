# Run these: steps only Armaan can do

The daily runs have no API keys, no GPU and no human labels. Every step that needs one of those is listed here as exact commands with the files it should produce. Run them, commit the result files to `autopilot`, and the next run picks them up.

Never paste a key into this repository or into a chat. Set keys as environment variables in your own shell.

## Ready to run now

Nothing yet. No code exists on Nov 26, 2026, so there is no command to run.

## Coming, with the slice that will add the exact commands

Each entry below is a placeholder. It becomes a real entry, with commands and expected output files, when its slice is done. Do not run anything from this table.

| Step | Needs | Added by slice | Output files it will produce |
|---|---|---|---|
| Snapshot the Wikipedia pages used by 4 imported tasks | network | 6 | `data/wikipedia/*.json` |
| Run the agent in a container instead of a plain process (optional) | Docker | 17 | none; it is a stronger way to run the same audit |
| Run the LLM judge over a sample of answers | model API key | 25 | `results/judge_scores_<backend>.jsonl` |
| Label the same sample by hand | about an hour of your time | 25 | `labels/human_v1.csv` |
| Fill in the price file | a dated price page for each backend | 27 | `config/prices.yaml` |
| Enable the CI workflow if a run could not push it | GitHub web or your laptop | 32 | `.github/workflows/ci.yml` |
| Baseline run of a small open model on the held-out split | GPU or a hosted endpoint | 34 | `results/heldout_before.jsonl` |
| Post-training run on the exported failures | GPU | 34 | adapter weights (not committed), `results/train_log.json` |
| Held-out run after post-training | GPU or a hosted endpoint | 34 | `results/heldout_after.jsonl` |

## Choices that are yours, with the default the runs will use

You do not need to answer these. The runs go ahead with the default, and you can change it later by editing this section.

1. The 4 imported tasks that need live Wikipedia. Default: keep them in the task file, tagged as not runnable offline, and leave them out of every offline run until you commit a snapshot.
2. Which small open model to post-train. Default: the scripts take the model name as an argument and name none.
3. Which model backends to support. Default: the Anthropic API and any OpenAI-compatible endpoint.
