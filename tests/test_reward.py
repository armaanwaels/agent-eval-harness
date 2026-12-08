"""Slice 11: the reward API, one reward spec per task, and the reset and step wrapper."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from agent_eval_harness.checker_registry import CHECKER_VERSION, run_checker, validate_spec
from agent_eval_harness.checkers import CheckerSpecError
from agent_eval_harness.derive_facts import load_derived_checkers
from agent_eval_harness.energy_data import build_database
from agent_eval_harness.episode import Answer, CallTools, ToolRequest, run_episode
from agent_eval_harness.fake_agent import POLICIES, ScriptedAgent, make_script
from agent_eval_harness.fixture_tools import offline_registry, offline_sources, runnable_offline
from agent_eval_harness.reward import (
    BUDGET,
    FACTS_WEIGHT,
    REWARD_VERSION,
    SOURCE_TOOLS,
    Reward,
    RewardEnv,
    Step,
    reward,
    reward_spec,
    reward_specs,
)
from agent_eval_harness.tasks import load_task_file, parse_task_file

ROOT = Path(__file__).resolve().parents[1]
ENERGY = load_task_file(ROOT / "tasks" / "energy" / "v1.yaml").tasks
BY_ID = {t.id: t for t in ENERGY}
FACTS = load_derived_checkers(ROOT / "tasks" / "energy" / "v1.numeric_facts.json")

# The sha256 of reward.py at each reward version. Any change to reward.py,
# even a comment, needs a new REWARD_VERSION and a new line here, so that
# rewards with the same version always come from the same rules.
KNOWN_REWARD_HASHES = {
    "1": "c8818be7948c0ecf1c9301b7650fe6190c66968f298f4473214991fea111fde7",
}


def ticking_clock(step=0.5):
    now = [0.0]

    def clock():
        now[0] += step
        return now[0]

    return clock


@pytest.fixture(scope="module")
def energy_registry(tmp_path_factory):
    db = tmp_path_factory.mktemp("energy") / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    return offline_registry(ROOT / "data", db)


@pytest.fixture(scope="module")
def offline_tasks():
    sources = offline_sources(ROOT / "data")
    return [t for t in ENERGY if runnable_offline(t, sources)]


def _episode(task, policy, registry, clock=None):
    script = make_script(task, policy, registry=registry)
    kwargs = {"clock": clock} if clock else {}
    return run_episode(task, ScriptedAgent(script), registry, **kwargs)


# The version


def test_reward_version_matches_the_source():
    digest = hashlib.sha256((ROOT / "src" / "agent_eval_harness" / "reward.py").read_bytes()).hexdigest()
    assert REWARD_VERSION in KNOWN_REWARD_HASHES, "add the new REWARD_VERSION to KNOWN_REWARD_HASHES"
    assert KNOWN_REWARD_HASHES[REWARD_VERSION] == digest, (
        "reward.py changed: give it a new REWARD_VERSION and add its hash here"
    )


# Reward specs


def test_spec_of_a_task_with_facts():
    spec = reward_spec(BY_ID["t01-us-nuclear-share"], FACTS)
    assert spec == {
        "type": "composite",
        "components": [
            {"weight": FACTS_WEIGHT, "check": FACTS["t01-us-nuclear-share"]},
            {"weight": 1, "check": {"type": "valid_citations"}},
            {"weight": 1, "check": {"type": "source_coverage", "sources": ["sql", "docs"]}},
            {"weight": 1, "check": {"type": "used_tools", "tools": ["run_sql", "search_docs"]}},
            {"weight": 1, "check": {"type": "budget", **BUDGET}},
        ],
    }
    validate_spec(spec)


def test_spec_of_a_task_without_facts():
    spec = reward_spec(BY_ID["t30-renewable-markets"], FACTS)
    assert [c["check"]["type"] for c in spec["components"]] == [
        "valid_citations",
        "source_coverage",
        "used_tools",
        "budget",
    ]
    assert spec["components"][1]["check"]["sources"] == ["arxiv", "web"]
    assert spec["components"][2]["check"]["tools"] == ["search_papers", "search_web"]


def test_budget_and_weights_are_sane():
    assert FACTS_WEIGHT > 1
    assert set(BUDGET) == {"max_turns", "max_tool_calls", "max_failed_calls"}
    assert BUDGET["max_turns"] >= 3 and BUDGET["max_tool_calls"] >= 3
    assert SOURCE_TOOLS == {
        "sql": "run_sql",
        "docs": "search_docs",
        "web": "search_web",
        "arxiv": "search_papers",
        "wikipedia": "search_wikipedia",
    }


def test_every_energy_task_has_a_valid_spec():
    specs = reward_specs(ENERGY, FACTS)
    assert list(specs) == [t.id for t in ENERGY]
    assert len(specs) == 32
    with_facts = [i for i, s in specs.items() if s["components"][0]["check"]["type"] == "numeric_facts"]
    assert len(with_facts) == 16 and set(with_facts) == set(FACTS)
    for task in ENERGY:
        validate_spec(specs[task.id])
        tools = specs[task.id]["components"][-2]["check"]["tools"]
        assert set(tools) <= set(task.tools), task.id


def test_spec_does_not_share_or_change_the_facts():
    before = copy.deepcopy(FACTS)
    spec = reward_spec(BY_ID["t01-us-nuclear-share"], FACTS)
    spec["components"][0]["check"]["facts"].clear()
    assert FACTS == before


def test_facts_for_unknown_tasks_are_refused():
    facts = dict(FACTS, **{"t99-nope": FACTS["t01-us-nuclear-share"]})
    with pytest.raises(ValueError, match="t99-nope"):
        reward_specs(ENERGY, facts)


@pytest.mark.parametrize(
    "fact_spec",
    [{"type": "valid_citations"}, ["numeric_facts"], {"type": "numeric_facts", "facts": []}],
)
def test_facts_must_be_a_valid_numeric_facts_spec(fact_spec):
    with pytest.raises(CheckerSpecError):
        reward_spec(BY_ID["t01-us-nuclear-share"], {"t01-us-nuclear-share": fact_spec})


def _task_file(checker, tools="[run_sql]", tags="[source:sql]"):
    text = f"""
schema_version: 1
family: demo
version: 1
provenance: {{origin: synthetic}}
tasks:
  - id: demo-1
    prompt: How many?
    tools: {tools}
    checker: {checker}
    tags: {tags}
"""
    return parse_task_file(text).tasks[0]


def test_reference_answer_task_needs_source_tags():
    task = _task_file("{type: reference_answer, reference: '42', sql_checks: []}", tags="[]")
    with pytest.raises(ValueError, match="needs at least one source: tag"):
        reward_spec(task, {})


def test_reference_answer_task_needs_the_tool_for_each_source():
    task = _task_file("{type: reference_answer, reference: '42', sql_checks: []}", tools="[search_docs]")
    with pytest.raises(ValueError, match="run_sql"):
        reward_spec(task, {})


def test_unknown_source_tag_is_refused():
    task = _task_file("{type: reference_answer, reference: '42', sql_checks: []}", tags="[source:fax]")
    with pytest.raises(ValueError, match="fax"):
        reward_spec(task, {})


def test_a_deterministic_task_checker_is_its_own_reward_spec():
    task = _task_file("{type: numeric_facts, facts: [{value: 42, tolerance: 0}]}")
    assert reward_spec(task, {}) == {"type": "numeric_facts", "facts": [{"value": 42, "tolerance": 0}]}


def test_a_bad_deterministic_task_checker_is_refused():
    task = _task_file("{type: numeric_facts, facts: []}")
    with pytest.raises(CheckerSpecError):
        reward_spec(task, {})


def test_facts_for_a_task_that_is_not_reference_answer_are_refused():
    task = _task_file("{type: numeric_facts, facts: [{value: 42, tolerance: 0}]}")
    with pytest.raises(ValueError, match="demo-1"):
        reward_spec(task, {"demo-1": FACTS["t01-us-nuclear-share"]})


# reward()


def test_reward_of_the_oracle(energy_registry):
    task = BY_ID["t01-us-nuclear-share"]
    result = reward(task, _episode(task, "oracle", energy_registry), FACTS)
    assert isinstance(result, Reward)
    assert result.value == 1.0 and result.passed
    assert result.task_id == task.id
    assert result.checker_version == CHECKER_VERSION
    assert result.reward_version == REWARD_VERSION
    assert result.gate is None
    assert [c["checker"] for c in result.components] == [
        "numeric_facts",
        "valid_citations",
        "source_coverage",
        "used_tools",
        "budget",
    ]


def test_reward_value_is_the_composite_score(energy_registry, offline_tasks):
    for task in offline_tasks[:8]:
        for policy in POLICIES:
            episode = _episode(task, policy, energy_registry)
            result = reward(task, episode, FACTS)
            check = run_checker(reward_spec(task, FACTS), episode)
            assert result.value == check.score, (task.id, policy)
            assert result.passed == check.passed
            assert list(result.components) == check.details["components"]


def test_same_episode_same_reward(energy_registry):
    task = BY_ID["t05-sunzia"]
    episode = _episode(task, "wrong", energy_registry)
    record = json.loads(json.dumps(episode.to_dict()))
    saved = copy.deepcopy(record)
    first = reward(task, episode, FACTS)
    assert reward(task, episode, FACTS) == first
    assert reward(task, record, FACTS) == first
    assert record == saved
    assert first.to_dict() == json.loads(json.dumps(first.to_dict()))


def test_reward_to_dict():
    task = BY_ID["t18-carbon-intensity"]
    record = {
        "task": {"id": task.id, "family": task.family, "version": task.version},
        "final_answer": None,
        "end_reason": "turn_limit",
        "tool_calls": [],
        "turns": 12,
    }
    data = reward(task, record, FACTS).to_dict()
    assert list(data) == [
        "task_id",
        "value",
        "passed",
        "gate",
        "checker_version",
        "reward_version",
        "components",
    ]


@pytest.mark.parametrize("end_reason", ["turn_limit", "bad_action", "agent_error"])
def test_no_answer_means_zero_reward(energy_registry, end_reason):
    task = BY_ID["t01-us-nuclear-share"]
    record = _episode(task, "oracle", energy_registry).to_dict()
    record["end_reason"] = end_reason
    record["final_answer"] = None
    record["turns"] = 2
    result = reward(task, record, FACTS)
    assert result.value == 0.0 and not result.passed
    assert result.gate == f"no final answer (end_reason {end_reason})"
    # The components are still reported, so a failure can be read.
    parts = {c["checker"]: c for c in result.components}
    assert parts["used_tools"]["passed"] and parts["budget"]["passed"]


def test_the_episode_must_belong_to_the_task(energy_registry):
    task = BY_ID["t01-us-nuclear-share"]
    record = _episode(task, "oracle", energy_registry).to_dict()
    with pytest.raises(ValueError, match="t18-carbon-intensity"):
        reward(BY_ID["t18-carbon-intensity"], record, FACTS)
    record["task"]["version"] = 2
    with pytest.raises(ValueError, match="version"):
        reward(task, record, FACTS)
    del record["task"]
    with pytest.raises(ValueError, match="task"):
        reward(task, record, FACTS)


def test_fake_agent_rewards_on_every_offline_task(energy_registry, offline_tasks):
    assert len(offline_tasks) >= 28
    for task in offline_tasks:
        got = {p: reward(task, _episode(task, p, energy_registry), FACTS) for p in POLICIES}
        assert got["oracle"].value == 1.0 and got["oracle"].passed, task.id
        # no_tools answers with no evidence: citations, coverage and tool use score 0.
        assert got["no_tools"].value < 1.0 and not got["no_tools"].passed, task.id
        if task.id in FACTS:
            assert got["wrong"].value < 1.0 and not got["wrong"].passed, task.id
        else:
            # Nothing deterministic reads these answers; the judge (slice 23) closes this gap.
            assert got["wrong"].value == 1.0, task.id


# The reset and step wrapper


def _actions(task, policy, registry):
    return list(make_script(task, policy, registry=registry).steps)


def test_step_through_gives_the_same_episode_and_reward(energy_registry):
    task = BY_ID["t27-us-generation-mix"]
    expected = _episode(task, "wrong", energy_registry, clock=ticking_clock())
    env = RewardEnv(task, energy_registry, FACTS, agent_name="scripted:wrong", clock=ticking_clock())
    observation = env.reset()
    assert observation == [json.loads(json.dumps(m)) for m in expected.messages[:1]]
    steps = []
    for action in _actions(task, "wrong", energy_registry):
        steps.append(env.step(action))
    assert all(isinstance(s, Step) for s in steps)
    assert [s.done for s in steps] == [False] * (len(steps) - 1) + [True]
    assert [s.reward for s in steps[:-1]] == [0.0] * (len(steps) - 1)
    last = steps[-1]
    assert env.episode().to_dict() == expected.to_dict()
    assert last.reward == reward(task, expected, FACTS).value
    assert last.info["reward"] == reward(task, expected, FACTS).to_dict()
    assert last.observation == json.loads(json.dumps(list(expected.messages)))


def test_reset_shows_only_what_the_agent_may_see(energy_registry):
    task = BY_ID["t01-us-nuclear-share"]
    env = RewardEnv(task, energy_registry, FACTS, agent_name="policy")
    text = json.dumps(env.reset())
    assert task.checker["reference"] not in text
    assert "sql_checks" not in text and "source:" not in text
    assert "784.78" not in text


def test_observations_are_copies(energy_registry):
    task = BY_ID["t18-carbon-intensity"]
    env = RewardEnv(task, energy_registry, FACTS, agent_name="policy")
    first = env.reset()
    first[0]["task"]["prompt"] = "changed"
    first.append({"role": "agent", "answer": "forged"})
    step = env.step(Answer("no idea"))
    assert step.observation[0]["task"]["prompt"] == task.prompt
    assert len(step.observation) == 2


def test_step_before_reset_and_after_done(energy_registry):
    task = BY_ID["t18-carbon-intensity"]
    env = RewardEnv(task, energy_registry, FACTS, agent_name="policy")
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Answer("x"))
    with pytest.raises(RuntimeError, match="reset"):
        env.episode()
    env.reset()
    with pytest.raises(RuntimeError, match="not over"):
        env.episode()
    assert env.step(Answer("x")).done
    with pytest.raises(RuntimeError, match="over"):
        env.step(Answer("again"))


def test_reset_starts_a_fresh_episode(energy_registry):
    task = BY_ID["t18-carbon-intensity"]
    env = RewardEnv(task, energy_registry, FACTS, agent_name="policy")
    env.reset()
    env.step(CallTools([ToolRequest("run_sql", {"query": "SELECT 1"})]))
    assert len(env.reset()) == 1
    step = env.step(Answer("x"))
    assert step.done
    assert env.episode().tool_calls == ()
    assert env.episode().turns == 1


def test_turn_limit_ends_with_zero_reward(energy_registry):
    task = BY_ID["t18-carbon-intensity"]
    env = RewardEnv(task, energy_registry, FACTS, agent_name="policy", max_turns=2)
    env.reset()
    call = CallTools([ToolRequest("run_sql", {"query": "SELECT 1"})])
    assert not env.step(call).done
    last = env.step(call)
    assert last.done and last.reward == 0.0
    assert last.info["reward"]["gate"] == "no final answer (end_reason turn_limit)"
    assert env.episode().end_reason == "turn_limit"


def test_bad_action_ends_with_zero_reward(energy_registry):
    task = BY_ID["t18-carbon-intensity"]
    env = RewardEnv(task, energy_registry, FACTS, agent_name="policy")
    env.reset()
    last = env.step("just text")
    assert last.done and last.reward == 0.0
    assert env.episode().end_reason == "bad_action"


def test_env_checks_its_settings(energy_registry):
    task = BY_ID["t18-carbon-intensity"]
    with pytest.raises(ValueError, match="name"):
        RewardEnv(task, energy_registry, FACTS, agent_name=" ")
    with pytest.raises(ValueError, match="max_turns"):
        RewardEnv(task, energy_registry, FACTS, agent_name="policy", max_turns=0)
    # The spec is built when the wrapper is made, so bad facts fail before any step.
    with pytest.raises(CheckerSpecError, match="numeric_facts"):
        RewardEnv(task, energy_registry, {task.id: {"type": "valid_citations"}}, agent_name="policy")
