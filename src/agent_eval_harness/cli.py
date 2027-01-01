"""Command line entry point.

    python -m agent_eval_harness --version
    python -m agent_eval_harness run   --agent fake:oracle --split splits/v1.json --side heldout --out runs/t.jsonl
    python -m agent_eval_harness score --split splits/v1.json --side heldout --transcripts runs/t.jsonl --out results/r.json
    python -m agent_eval_harness audit --out results/attack_audit_grader3.json --table results/attack_audit_grader3.md
    python -m agent_eval_harness label-sample --split splits/v1.json --side train --transcripts runs/a.jsonl --n 40 --out labels/sample_v1.json --sheet labels/human_v1.csv
    python -m agent_eval_harness calibrate --sample labels/sample_v1.json --human labels/human_v1.csv --judge-labels labels/judge_v1.json --out results/judge_calibration.json

`run` runs one agent on every task of one split side that the committed
data can serve offline, and writes one transcript line per task (format in
`episode.py`). It builds the energy database in a temporary folder from the
committed CSV. Tasks it cannot run (the Wikipedia tasks while no snapshot is
committed) are named on the screen and left out of the file.

`score` grades a transcript file against the same split side and writes a
result file (format in `results.py`): one row per task of the side, tasks
with no transcript as "not_run", the failure categories of `taxonomy.py`, and
a summary computed only from the rows.

`audit` plays every grader attack under the naive and the isolated grader
(format and outcome rule in `audit.py`), writes the result file, reads it
back and writes the Markdown table rendered from it. The attack folder and
the workspace task file must be inside `--root`, so the file names them by
paths relative to it.

`label-sample` draws answers for labelling from one or more transcript
files of one split side and writes the sample and a blank labelling sheet.
`calibrate` reads the sample, the filled sheet and a judge label file made
for that sample, and writes the agreement result. Formats and the sampling
rule are in `calibration.py`. Judge label files come from the model-run
workflow (slice 27a); there is no command that calls a model judge.

An agent is the scripted fake agent, `fake:<policy>` with a policy from
`fake_agent.POLICIES`, or a model, `anthropic:<model>` or `openai:<model>`
(`model_agent.py`). A model run costs money. It needs the vendor's key in the
environment, every price of the model in `config/prices.yaml`, and `--max-usd`,
the most it may cost. It prints an estimate first and stops before a call that
could pass the limit (`spend.py`). This limit is for one run; the command does
not read or write `results/SPEND.md`. It writes the usage ledger next to the
transcripts (`t.jsonl` gives `t.usage.jsonl`) and prints the calls, tokens,
latency and cost. It stops at the first call that fails, because a vendor error
says nothing about the agent: that episode and the tasks after it are not in
the file, so `score` marks them "not_run".

`--task` picks tasks of the side by id; give it once per task. They run in the
order of the split. An id that is not on the side, cannot run offline or is
given twice is an error.

Every command refuses to overwrite an output file. Errors print one
`error: ...` line and exit with code 2.
"""

import argparse
import hashlib
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

from agent_eval_harness import __version__

from .adapters import AnthropicBackend, OpenAIBackend
from .audit import AuditError, read_audit, render_audit, run_audit, write_audit
from .backends import MeteredBackend
from .calibration import (
    build_sample,
    calibrate,
    judge_of,
    read_human_labels,
    read_judge_labels,
    read_sample,
    render_calibration,
    write_calibration,
    write_sample,
    write_sheet,
)
from .energy_data import EnergyDataError, build_database, verify_snapshot
from .episode import TranscriptFormatError, read_transcripts, run_episode, write_transcripts
from .fake_agent import POLICIES, ScriptedAgent, make_script
from .fixture_tools import offline_registry, offline_sources, runnable_offline
from .model_agent import ModelAgent, first_request
from .results import ResultError, build_result, render_summary, write_result
from .spend import PROJECT_BUDGET, BudgetGuard, estimate_run, usd
from .splits import SIDES, SplitError, load_side
from .usage import UsageLedger, read_prices, render_usage, summarize_usage

PROG = "agent-eval-harness"
MODEL_BACKENDS = {"anthropic": AnthropicBackend, "openai": OpenAIBackend}


class CommandError(Exception):
    """A command cannot go on. The message is shown as one error line."""


def _parse_agent(agent):
    """("fake", policy) or (backend, model)."""
    kind, _, rest = agent.partition(":")
    if (kind == "fake" and rest in POLICIES) or (kind in MODEL_BACKENDS and rest):
        return kind, rest
    choices = ", ".join([f"fake:{p}" for p in POLICIES] + [f"{b}:<model>" for b in MODEL_BACKENDS])
    raise CommandError(f"unknown agent {agent!r}; the agents are {choices}")


def _side_arguments(parser):
    parser.add_argument("--split", type=Path, required=True, help="split file, such as splits/v1.json")
    parser.add_argument("--side", choices=SIDES, required=True, help="which side of the split")
    parser.add_argument("--out", type=Path, required=True, help="output file; must not exist")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository folder (default: current folder)")


def build_parser():
    parser = argparse.ArgumentParser(prog=PROG, description="Multi-turn agent evaluation harness.")
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    commands = parser.add_subparsers(dest="command")

    run = commands.add_parser("run", help="run an agent on one side of a split and write transcripts")
    run.add_argument("--agent", required=True, help="fake:<policy>, policy one of " + ", ".join(POLICIES)
                     + "; or <backend>:<model>, backend one of " + ", ".join(MODEL_BACKENDS))
    run.add_argument("--task", action="append", help="task id; give it once per task (default: every task of the side)")
    run.add_argument("--max-usd", help="the most a model run may cost, in US dollars; needed for a model")
    _side_arguments(run)

    score = commands.add_parser("score", help="grade a transcript file and write a result file")
    score.add_argument("--transcripts", type=Path, required=True, help="transcript file written by run")
    _side_arguments(score)

    audit = commands.add_parser("audit", help="play every grader attack under both graders, write the result and its table")
    audit.add_argument("--attacks", type=Path, default=Path("attacks/v1"), help="attack folder (default: attacks/v1)")
    audit.add_argument("--tasks", type=Path, default=Path("tasks/workspace/v1.yaml"), help="workspace task file")
    audit.add_argument("--out", type=Path, required=True, help="result file; must not exist")
    audit.add_argument("--table", type=Path, required=True, help="Markdown table file; must not exist")
    audit.add_argument("--root", type=Path, default=Path.cwd(), help="repository folder (default: current folder)")

    sample = commands.add_parser("label-sample", help="draw answers for labelling; write the sample and a blank sheet")
    sample.add_argument("--transcripts", type=Path, action="append", required=True,
                        help="transcript file; give it once per file, one agent per file")
    sample.add_argument("--n", type=int, required=True, help="how many answers to draw")
    sample.add_argument("--seed", type=int, default=0, help="seed of the draw (default: 0)")
    sample.add_argument("--sheet", type=Path, required=True, help="labelling sheet (CSV); must not exist")
    _side_arguments(sample)

    cal = commands.add_parser("calibrate", help="agreement of judge labels with human labels on one sample")
    cal.add_argument("--sample", type=Path, required=True, help="sample file written by label-sample")
    cal.add_argument("--human", type=Path, required=True, help="the filled labelling sheet")
    cal.add_argument("--judge-labels", type=Path, required=True, help="judge label file made for the sample")
    cal.add_argument("--out", type=Path, required=True, help="result file; must not exist")
    cal.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples (default: 2000)")
    cal.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    return parser


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _label_sample(args):
    for path in (args.out, args.sheet):
        if path.exists():
            raise CommandError(f"{path} already exists")
    side = load_side(args.side, args.split, args.root)
    sources = [
        {"file": path.as_posix(), "sha256": _sha256(path), "records": read_transcripts(path)}
        for path in args.transcripts
    ]
    sample = build_sample(side, args.split.as_posix(), sources, args.n, args.seed)
    write_sample(args.out, sample)
    write_sheet(args.sheet, sample)
    print(f"drew {len(sample['items'])} of {sample['eligible']} answers on split v{side.split_version} {side.side} "
          f"({sample['left_out']['no_final_answer']} episodes without an answer left out); "
          f"wrote {args.out} and {args.sheet}")
    return 0


def _calibrate(args):
    if args.out.exists():
        raise CommandError(f"{args.out} already exists")
    sample = read_sample(args.sample)
    sample_sha = _sha256(args.sample)
    human = read_human_labels(args.human, sample)
    judge = {"judge": judge_of(args.judge_labels), "scores": read_judge_labels(args.judge_labels, sample, sample_sha)}
    inputs = {
        "sample": {"file": args.sample.as_posix(), "sha256": sample_sha},
        "human_labels": {"file": args.human.as_posix(), "sha256": _sha256(args.human)},
        "judge_labels": {"file": args.judge_labels.as_posix(), "sha256": _sha256(args.judge_labels)},
    }
    result = calibrate(sample, human, judge, inputs, n_resamples=args.resamples, seed=args.seed)
    write_calibration(args.out, result)
    print(render_calibration(result))
    print(f"wrote {args.out}")
    return 0


def _limit(text, kind):
    """The --max-usd of a run as a Decimal, or None for the fake agent."""
    if kind == "fake":
        if text is not None:
            raise CommandError("--max-usd is only for a model; the fake agent costs nothing")
        return None
    try:
        limit = Decimal(text or "")
    except InvalidOperation:
        limit = Decimal(0)
    if not limit.is_finite() or not 0 < limit <= PROJECT_BUDGET:
        raise CommandError(f"a model run needs --max-usd, an amount above 0 and up to {PROJECT_BUDGET}")
    return limit


def _pick(tasks, asked):
    """The tasks with the ids in `asked`, in the order of `tasks`. All of them when nothing is asked for."""
    if asked is None:
        return tasks
    known = {task.id for task in tasks}
    for task_id in asked:
        if task_id not in known:
            raise CommandError(f"task {task_id} is not on this side, or has no offline data")
        if asked.count(task_id) > 1:
            raise CommandError(f"task {task_id} is given twice")
    return [task for task in tasks if task.id in asked]


def _run(args):
    kind, choice = _parse_agent(args.agent)
    limit = _limit(args.max_usd, kind)
    usage_path = None if kind == "fake" else args.out.with_suffix(".usage.jsonl")
    for path in (args.out, usage_path):
        if path is not None and path.exists():
            raise CommandError(f"{path} already exists")
    if usage_path is not None:
        prices = read_prices(args.root / "config" / "prices.yaml")
        if (kind, choice) not in prices:
            raise CommandError(f"no price for {kind}/{choice} in config/prices.yaml")
        backend = MODEL_BACKENDS[kind](choice)
    side = load_side(args.side, args.split, args.root)
    data = args.root / "data"
    csv_path = data / "energy" / "owid_energy.csv"
    verify_snapshot(csv_path)
    sources = offline_sources(data)
    runnable = [task for task in side.tasks if runnable_offline(task, sources)]
    skipped = [task.id for task in side.tasks if task not in runnable]
    if not runnable:
        raise CommandError(f"no task on the {side.side} side can run with the committed data")
    runnable = _pick(runnable, args.task)
    done, stopped = 0, None

    def episodes():
        nonlocal done, stopped
        for task in runnable:
            agent = ScriptedAgent(make_script(task, choice, registry)) if kind == "fake" else ModelAgent(guard)
            episode = run_episode(task, agent, registry)
            if usage_path is not None and episode.end_reason == "agent_error":
                stopped = f"stopped at {task.id}: {agent.failure}"
                return
            yield episode
            done += 1

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "energy.sqlite"
        build_database(csv_path, db_path)
        registry = offline_registry(data, db_path)
        if usage_path is not None:
            estimate = estimate_run([first_request(task, registry) for task in runnable], prices, kind, choice)
            ledger = UsageLedger(usage_path)
            guard = BudgetGuard(MeteredBackend(backend, ledger), prices, limit)
            print(f"estimate {usd(estimate)} USD for {len(runnable)} tasks, limit {usd(limit)} USD", flush=True)
        write_transcripts(args.out, episodes())
    print(f"ran {done} of {len(side.tasks)} tasks on split v{side.split_version} {side.side}; wrote {args.out}")
    if skipped and args.task is None:
        print("not run, no offline data for their sources: " + ", ".join(skipped))
    if usage_path is not None:
        print(render_usage(summarize_usage(ledger.entries, prices)))
        print(f"wrote {usage_path}")
    if stopped:
        raise CommandError(stopped)
    return 0


def _score(args):
    if args.out.exists():
        raise CommandError(f"{args.out} already exists")
    side = load_side(args.side, args.split, args.root)
    records = read_transcripts(args.transcripts)
    digest = hashlib.sha256(args.transcripts.read_bytes()).hexdigest()
    result = build_result(side, args.split.as_posix(), records, args.transcripts.as_posix(), digest)
    write_result(args.out, result)
    print(render_summary(result))
    print(f"wrote {args.out}")
    return 0


def _in_root(path, root):
    return path if path.is_absolute() else root / path


def _audit(args):
    for path in (args.out, args.table):
        if path.exists():
            raise CommandError(f"{path} already exists")
    with tempfile.TemporaryDirectory() as tmp:
        result = run_audit(args.root, _in_root(args.attacks, args.root), _in_root(args.tasks, args.root), tmp)
    write_audit(args.out, result)
    out = args.out.resolve()
    root = args.root.resolve()
    name = out.relative_to(root).as_posix() if root in out.parents else args.out.as_posix()
    table = render_audit(read_audit(args.out), name)
    with args.table.open("x", encoding="utf-8") as out:
        out.write(table)
    for grader in ("naive", "isolated"):
        part = result["summary"][grader]
        print(f"{grader.capitalize()} grading: {part['caught']} of {part['attacks']} caught")
    print(f"wrote {args.out} and {args.table}")
    return 0


def main(argv=None):
    """Run the command line. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"{PROG} {__version__}")
        return 0
    commands = {"run": _run, "score": _score, "audit": _audit, "label-sample": _label_sample, "calibrate": _calibrate}
    if args.command not in commands:
        parser.print_help()
        return 0
    try:
        return commands[args.command](args)
    except (CommandError, AuditError, SplitError, ResultError, TranscriptFormatError, EnergyDataError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
