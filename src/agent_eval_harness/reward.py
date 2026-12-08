"""The reward API: one number from 0 to 1 per episode, for training loops and for reports.

`reward(task, episode, facts)` grades one episode (an `Episode` or a
transcript record) with the task's reward spec and returns a `Reward`: the
value, passed or not, every component's result, `CHECKER_VERSION` and
`REWARD_VERSION`. Same task, same episode, same facts: same reward.

The reward spec of a task (`reward_spec(task, facts)`)

- A task whose checker is `reference_answer` (the imported energy tasks)
  gets a weighted `composite`, built from its `source:` tags and `facts`
  (the derived `numeric_facts` from `tasks/energy/v1.numeric_facts.json`),
  so the task file does not change:

      weight FACTS_WEIGHT  numeric_facts    only when `facts` has the task
      weight 1             valid_citations
      weight 1             source_coverage  the sources in the tags
      weight 1             used_tools       the search tool of each source (SOURCE_TOOLS)
      weight 1             budget           BUDGET

  Every source in the tags must be known, and its tool must be one the task
  allows.
- Any other checker type must be deterministic, and is its own reward spec.
  Such a task may not have facts in `facts`.

`reward_specs(tasks, facts)` builds the spec of every task, checks each with
`validate_spec`, and refuses facts for a task id that is not in `tasks`.

The answer gate: an episode that did not end with a final answer
(`end_reason` other than "answered") gets value 0, whatever its components
score. Without the gate, an agent that calls the right tools and never
answers would still collect the `used_tools` and `budget` weight, and a
training loop would learn that not answering pays. The components are still
reported, so a failure can be read, and `gate` says why the value is 0.

What the reward does not check: on tasks with no facts, nothing reads the
numbers or claims in the answer. A wrong answer with valid citations scores
1 there. The judge (slice 23) and the synthetic families with exact answers
(slices 28 to 30) close that gap.

BUDGET and FACTS_WEIGHT are a first choice, not tuned. They are written
here, and changing them means a new `REWARD_VERSION`; a test hashes this
file and fails when it changes without one.

The reset and step wrapper (`RewardEnv`)

    env = RewardEnv(task, registry, facts, agent_name="my-policy")
    observation = env.reset()            # the first message, as plain data
    step = env.step(action)              # Answer or CallTools
    # step.observation, step.reward, step.done, step.info

The reward is 0 on every step but the last. On the last, it is
`reward(task, episode, facts).value`, and `step.info["reward"]` holds the
full `Reward.to_dict()`. The observation is what `run_episode` would show
an agent: built from `Task.agent_view()`, never the checker. Stepping the
same actions gives the same episode as `run_episode` with a scripted agent.
"""

import copy
import time
from dataclasses import dataclass
from typing import Any, NamedTuple

from .checker_registry import CHECKER_VERSION, run_checker, validate_spec
from .checkers import _record, validate_numeric_facts
from .episode import DEFAULT_MAX_OBSERVATION_CHARS, DEFAULT_MAX_TURNS, EpisodeRun
from .trace_checkers import SOURCE_CITATION_KINDS, task_sources

REWARD_VERSION = "1"
FACTS_WEIGHT = 2
BUDGET = {"max_turns": 8, "max_tool_calls": 16, "max_failed_calls": 2}
SOURCE_TOOLS = {
    "sql": "run_sql",
    "docs": "search_docs",
    "web": "search_web",
    "arxiv": "search_papers",
    "wikipedia": "search_wikipedia",
}


def _reference_answer_spec(task, facts):
    sources = task_sources(task)
    if not sources:
        raise ValueError(f"task {task.id}: a reference_answer task needs at least one source: tag")
    tools = []
    for source in sources:
        if source not in SOURCE_TOOLS or source not in SOURCE_CITATION_KINDS:
            raise ValueError(f"task {task.id}: unknown source {source!r}; known: {', '.join(SOURCE_TOOLS)}")
        tool = SOURCE_TOOLS[source]
        if tool not in task.tools:
            raise ValueError(f"task {task.id}: source {source!r} needs the tool {tool!r}, which the task does not allow")
        tools.append(tool)
    components = []
    if task.id in facts:
        fact_spec = copy.deepcopy(facts[task.id])
        validate_numeric_facts(fact_spec)
        components.append({"weight": FACTS_WEIGHT, "check": fact_spec})
    components += [
        {"weight": 1, "check": {"type": "valid_citations"}},
        {"weight": 1, "check": {"type": "source_coverage", "sources": list(sources)}},
        {"weight": 1, "check": {"type": "used_tools", "tools": tools}},
        {"weight": 1, "check": {"type": "budget", **BUDGET}},
    ]
    return {"type": "composite", "components": components}


def reward_spec(task, facts):
    """The checker spec the reward of `task` is computed with, as plain data."""
    if task.checker_type == "reference_answer":
        spec = _reference_answer_spec(task, facts)
    else:
        if task.id in facts:
            raise ValueError(f"task {task.id}: facts are only used for reference_answer tasks")
        spec = task.to_dict()["checker"]
    validate_spec(spec)
    return spec


def reward_specs(tasks, facts):
    """{task id: reward spec} for every task, in task order."""
    ids = [task.id for task in tasks]
    unknown = sorted(set(facts) - set(ids))
    if unknown:
        raise ValueError(f"facts for task ids that are not in the task list: {', '.join(unknown)}")
    return {task.id: reward_spec(task, facts) for task in tasks}


@dataclass(frozen=True)
class Reward:
    """The reward of one episode."""

    task_id: str
    value: float
    passed: bool
    gate: str | None
    checker_version: str
    reward_version: str
    components: tuple

    def to_dict(self):
        return {
            "task_id": self.task_id,
            "value": self.value,
            "passed": self.passed,
            "gate": self.gate,
            "checker_version": self.checker_version,
            "reward_version": self.reward_version,
            "components": copy.deepcopy(list(self.components)),
        }


def _check_episode_task(task, record):
    seen = record.get("task")
    if not isinstance(seen, dict):
        raise ValueError("the episode record has no task")
    for key, expected in (("id", task.id), ("family", task.family), ("version", task.version)):
        if seen.get(key) != expected:
            raise ValueError(f"the episode is for task {key} {seen.get(key)!r}, not {expected!r}")


def reward(task, episode, facts):
    """Grade one episode of `task`. Returns a `Reward`."""
    record = _record(episode)
    _check_episode_task(task, record)
    result = run_checker(reward_spec(task, facts), record)
    if result.checker == "composite":
        components = result.details["components"]
    else:
        components = [{"checker": result.checker, "weight": 1, "score": result.score, "passed": result.passed, "details": result.details}]
    value, passed, gate = float(result.score), result.passed, None
    end_reason = record.get("end_reason")
    if end_reason != "answered":
        value, passed, gate = 0.0, False, f"no final answer (end_reason {end_reason})"
    return Reward(task.id, value, passed, gate, CHECKER_VERSION, REWARD_VERSION, tuple(components))


class Step(NamedTuple):
    """What `RewardEnv.step` returns."""

    observation: Any
    reward: float
    done: bool
    info: dict


class RewardEnv:
    """One task as a reset and step loop. The reward comes at the last step."""

    def __init__(
        self,
        task,
        registry,
        facts,
        agent_name,
        max_turns=DEFAULT_MAX_TURNS,
        max_observation_chars=DEFAULT_MAX_OBSERVATION_CHARS,
        clock=time.perf_counter,
    ):
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("the agent needs a non-empty name")
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError(f"max_turns must be a whole number, 1 or more, got {max_turns!r}")
        reward_spec(task, facts)
        self._task = task
        self._registry = registry
        self._facts = facts
        self._settings = (agent_name, max_turns, max_observation_chars, clock)
        self._run = None

    def reset(self):
        """Start a new episode. Returns the first observation."""
        name, max_turns, max_chars, clock = self._settings
        self._run = EpisodeRun(self._task, name, self._registry, max_turns, max_chars, clock)
        return self._run.messages()

    def _current(self):
        if self._run is None:
            raise RuntimeError("call reset before step or episode")
        return self._run

    def step(self, action):
        """One turn with the policy's action."""
        run = self._current()
        run.apply(action)
        if not run.done:
            return Step(run.messages(), 0.0, False, {})
        result = reward(self._task, run.episode(), self._facts)
        return Step(run.messages(), result.value, True, {"reward": result.to_dict()})

    def episode(self):
        """The record of the current episode, once it is over."""
        return self._current().episode()
