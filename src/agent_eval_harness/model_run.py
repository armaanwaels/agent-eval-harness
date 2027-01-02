"""Paid runs: the request file, `model-run`, and the parts `run` shares with it (slice 27a).

The request file
----------------

`runs/requests/<name>.yaml` asks for one run. The name of the run is the name
of the file. All keys are needed and no other is allowed:

    format: agent-eval-harness/run-request
    format_version: 1
    kind: agent                  # the only kind so far
    backend: anthropic           # or openai
    model: claude-haiku-5-5      # with a price in config/prices.yaml
    split: splits/v1.json
    side: train                  # or heldout
    tasks: [t01-us-nuclear-share]
    max_usd: "0.50"              # in quotes: the most the run may cost
    reason: What the run is meant to show.

The folder holds request files only. A push to `autopilot` that changes it
starts `.github/workflows/model-run.yml`.

The two commands
----------------

They are apart so that the workflow can push the reservation in between. A run
that dies, or a job that is started again, then finds its request reserved.

`model-run reserve` takes the waiting request: the one with no line in
`results/SPEND.md`. None is fine, two are an error. It checks that the request
can run, works out the estimate (`spend.py`), refuses it when the estimate
would take the project past its budget, and reserves the smaller of the
estimate and `max_usd`. It makes no call and needs no key.

`model-run play` runs a reserved request with the reserved amount as the limit
of its guard. It writes `runs/<name>.jsonl` and `runs/<name>.usage.jsonl`, and
always settles, also after a failed call, an interrupt or a missing key. Only a
process that is killed leaves the reservation open, and then it counts in full.

A request runs once. To try again, write a new file with a new name. A request
that was refused stays waiting until its file is changed or deleted.
"""

import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from .adapters import AnthropicBackend, OpenAIBackend
from .backends import MeteredBackend
from .energy_data import build_database, verify_snapshot
from .episode import run_episode, write_transcripts
from .fixture_tools import offline_registry, offline_sources, runnable_offline
from .model_agent import ModelAgent, first_request
from .spend import _NAME, PROJECT_BUDGET, BudgetGuard, SpendError, estimate_run, read_spend, reserve, settle, spend_total, usd
from .splits import SIDES, load_side
from .tasks import _StrictLoader
from .usage import UsageLedger, read_prices

MODEL_BACKENDS = {"anthropic": AnthropicBackend, "openai": OpenAIBackend}
REQUEST_FORMAT = "agent-eval-harness/run-request"
REQUEST_VERSION = 1
REQUEST_KEYS = ("format", "format_version", "kind", "backend", "model", "split", "side", "tasks", "max_usd", "reason")
REQUESTS = Path("runs") / "requests"
SPEND = Path("results") / "SPEND.md"
PRICES = Path("config") / "prices.yaml"


class RequestError(ValueError):
    """A request file is wrong, or the request cannot run."""


def utc_today():
    return datetime.now(UTC).date()


# Shared with `run`


def usage_path(out):
    """The ledger that belongs to a transcript file."""
    return out.with_suffix(".usage.jsonl")


def parse_limit(text):
    """An amount in dollars above 0 and up to the project budget, or None."""
    try:
        limit = Decimal(text)
    except InvalidOperation:
        return None
    return limit if limit.is_finite() and 0 < limit <= PROJECT_BUDGET else None


def _pick(tasks, asked):
    """The tasks with the ids in `asked`, in the order of `tasks`. All of them when nothing is asked for."""
    if asked is None:
        return tasks
    known = {task.id for task in tasks}
    for task_id in asked:
        if task_id not in known:
            raise RequestError(f"task {task_id} is not on this side, or has no offline data")
        if asked.count(task_id) > 1:
            raise RequestError(f"task {task_id} is given twice")
    return [task for task in tasks if task.id in asked]


@contextmanager
def open_tasks(root, split, side_name, asked=None):
    """(the split side, the tasks to play, their tools). The energy database lives as long as the context."""
    side = load_side(side_name, split, root)
    data = root / "data"
    csv_path = data / "energy" / "owid_energy.csv"
    verify_snapshot(csv_path)
    sources = offline_sources(data)
    runnable = [task for task in side.tasks if runnable_offline(task, sources)]
    if not runnable:
        raise RequestError(f"no task on the {side.side} side can run with the committed data")
    tasks = _pick(runnable, asked)
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "energy.sqlite"
        build_database(csv_path, db_path)
        yield side, tasks, offline_registry(data, db_path)


class ModelRun:
    """One run of a model over some tasks, with its ledger and its guard.

    `done` counts the finished episodes. `stopped` says why the run ended early, or is None.
    """

    def __init__(self, backend, prices, limit, out):
        self.ledger = UsageLedger(usage_path(out))
        self.guard = BudgetGuard(MeteredBackend(backend, self.ledger), prices, limit)
        self.done = 0
        self.stopped = None
        self._out = out

    def _episodes(self, tasks, registry):
        for task in tasks:
            agent = ModelAgent(self.guard)
            episode = run_episode(task, agent, registry)
            if episode.end_reason == "agent_error":
                self.stopped = f"stopped at {task.id}: {agent.failure}"
                return
            yield episode
            self.done += 1

    def play(self, tasks, registry):
        """Write the transcripts, each as soon as its episode ends. Stops at the first call that fails."""
        write_transcripts(self._out, self._episodes(tasks, registry))


# The request file


@dataclass(frozen=True)
class RunRequest:
    name: str
    backend: str
    model: str
    split: str
    side: str
    tasks: tuple
    max_usd: Decimal
    reason: str


def _field_problem(data):
    """A message if a field is not valid, else None."""
    fixed = {"format": REQUEST_FORMAT, "format_version": REQUEST_VERSION, "kind": "agent"}
    for key, value in fixed.items():
        if type(data[key]) is not type(value) or data[key] != value:
            return f"{key} must be {value!r}"
    for key in ("backend", "model", "split", "side", "max_usd", "reason"):
        if not isinstance(data[key], str) or not data[key].strip():
            return f"{key} must be text (put a number in quotes)"
    if data["backend"] not in MODEL_BACKENDS:
        return f"backend must be one of {', '.join(MODEL_BACKENDS)}"
    if not re.fullmatch(r"[^\s|]+", data["model"]):
        return "model must be a name without spaces"
    if not re.fullmatch(r"splits/v[0-9]+\.json", data["split"]):
        return "split must be a split file such as splits/v1.json"
    if data["side"] not in SIDES:
        return f"side must be one of {', '.join(SIDES)}"
    if not isinstance(data["tasks"], list) or not data["tasks"] or not all(isinstance(t, str) for t in data["tasks"]):
        return "tasks must be a list of one or more task ids"
    if parse_limit(data["max_usd"]) is None:
        return f"max_usd must be an amount above 0 and up to {PROJECT_BUDGET}"
    return None


def read_request(path):
    """Read and check a request file."""
    path = Path(path)
    if path.suffix != ".yaml" or not _NAME.fullmatch(path.stem):
        raise RequestError(f"{path}: a request is named <name>.yaml, in lower case letters, digits, dots, dashes or underscores")
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)
    except (yaml.YAMLError, ValueError) as error:
        raise RequestError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(data, dict):
        raise RequestError(f"{path}: must be a mapping")
    wrong = sorted(map(str, set(data) ^ set(REQUEST_KEYS)))
    problem = f"missing or unknown key(s): {', '.join(wrong)}" if wrong else _field_problem(data)
    if problem:
        raise RequestError(f"{path}: {problem}")
    return RunRequest(path.stem, data["backend"], data["model"], data["split"], data["side"], tuple(data["tasks"]),
                      parse_limit(data["max_usd"]), data["reason"])


def waiting_request(root):
    """The request with no line in the spend file, or None."""
    folder = root / REQUESTS
    files = sorted(folder.iterdir()) if folder.exists() else []
    seen = {row["request"] for row in read_spend(root / SPEND)}
    waiting = [path for path in files if path.stem not in seen]
    if len(waiting) > 1:
        raise RequestError(f"more than one request is waiting ({', '.join(path.name for path in waiting)}); keep one")
    return read_request(waiting[0]) if waiting else None


# The two commands


def reserve_waiting(root):
    """Reserve the waiting request. Returns (request, estimate, reserved amount), or None when none is waiting."""
    request = waiting_request(root)
    if request is None:
        return None
    prices = read_prices(root / PRICES)
    with open_tasks(root, root / request.split, request.side, request.tasks) as (_, tasks, registry):
        estimate = estimate_run([first_request(task, registry) for task in tasks], prices, request.backend, request.model)
    total = spend_total(read_spend(root / SPEND))
    if total + estimate > PROJECT_BUDGET:
        raise SpendError(f"{usd(total)} USD are counted so far, and the estimate of {usd(estimate)} USD would pass the "
                         f"budget of {usd(PROJECT_BUDGET)} USD")
    amount = min(estimate, request.max_usd)
    reserve(root / SPEND, utc_today(), request.name, request.backend, request.model, amount)
    return request, estimate, amount


def _reserved_amount(rows, request):
    mine = [row for row in rows if row["request"] == request.name]
    if [row["entry"] for row in mine] != ["reserved"]:
        raise SpendError(f"request {request.name} has no open reservation")
    if mine[0]["model"] != f"{request.backend}/{request.model}":
        raise SpendError(f"request {request.name} was reserved for {mine[0]['model']}, not {request.backend}/{request.model}")
    return mine[0]["usd"]


def play_reserved(root, name):
    """Run a reserved request and settle it. Returns the `ModelRun`, also when it stopped at a failed call."""
    request = read_request(root / REQUESTS / f"{name}.yaml")
    if request.name != name:
        raise RequestError(f"{name!r} is not the plain name of a request")
    amount = _reserved_amount(read_spend(root / SPEND), request)
    out = root / "runs" / f"{name}.jsonl"
    run = None
    try:
        for path in (out, usage_path(out)):
            if path.exists():
                raise RequestError(f"{path} already exists")
        prices = read_prices(root / PRICES)
        backend = MODEL_BACKENDS[request.backend](request.model)
        with open_tasks(root, root / request.split, request.side, request.tasks) as (_, tasks, registry):
            run = ModelRun(backend, prices, amount, out)
            run.play(tasks, registry)
    finally:  # no ModelRun means that no call was made
        entries, spent = ([], Decimal(0)) if run is None else (run.ledger.entries, run.guard.spent)
        settle(root / SPEND, utc_today(), name, entries, spent)
    return run
