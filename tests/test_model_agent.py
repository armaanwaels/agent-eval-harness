"""Tests for the model agent and the model judge, over the scripted backend. No model is called."""

import hashlib
import json

import pytest

from agent_eval_harness.adapters import AnthropicBackend
from agent_eval_harness.backends import BackendError, MeteredBackend, ModelReply, ScriptedBackend, ToolUse
from agent_eval_harness.checkers import CITATION_HELP
from agent_eval_harness.episode import run_episode
from agent_eval_harness.judge import Judge, judge_relevance, relevance_request
from agent_eval_harness.model_agent import PROMPT_VERSION, SYSTEM_PROMPT, ModelAgent, ModelJudge, first_request
from agent_eval_harness.reward import BUDGET
from agent_eval_harness.tasks import Provenance, Task
from agent_eval_harness.tools import Param, Tool, ToolRegistry
from agent_eval_harness.usage import Usage, UsageLedger

USAGE = Usage(input_tokens=5, output_tokens=2)
SECRET = "the reference answer"


class Repeat(Tool):
    name = "repeat"
    description = "Repeats a letter."
    parameters = {"n": Param("integer", "how many times")}

    def run(self, n):
        return "x" * n


def _task():
    return Task(id="t1", version=1, family="test", prompt="How much coal?", tools=("repeat",),
                checker={"type": "reference_answer", "reference": SECRET}, provenance=Provenance(origin="synthetic"), tags=("source:sql",))


def _registry():
    registry = ToolRegistry()
    registry.register(Repeat())
    return registry


def _reply(text="", stop="end", calls=(), replay=None):
    return ModelReply(text=text, stop_reason=stop, usage=USAGE, served_model="m-1",
                      tool_calls=[ToolUse(*call) for call in calls], replay=replay)


def _calls(*calls, **more):
    return _reply(stop="tool_calls", calls=calls, **more)


def _run(*replies, **limits):
    backend = ScriptedBackend(replies)
    agent = ModelAgent(backend)
    return run_episode(_task(), agent, _registry(), **limits), backend.requests, agent


# The agent


def test_the_first_request_holds_the_question_the_tools_and_no_checker():
    episode, requests, _ = _run(_reply("42"))
    assert (episode.end_reason, episode.final_answer, episode.turns) == ("answered", "42", 1)
    request = requests[0]
    assert request.role == "agent"
    assert request.messages == ({"role": "user", "text": "How much coal?"},)
    assert [tool["name"] for tool in request.tools] == ["repeat"]
    assert request.schema is None
    assert request.system == f"{SYSTEM_PROMPT}\n\n{CITATION_HELP}"
    assert SECRET not in json.dumps([request.system, request.messages, request.tools])


def test_first_request_is_what_the_model_would_get_first():
    _, requests, _ = _run(_reply("42"))
    assert first_request(_task(), _registry()) == requests[0]


def test_the_prompt_names_the_limits_that_are_graded():
    for limit in ("{max_turns} turns", "{max_tool_calls} tool calls", "{max_failed_calls} failed"):
        assert limit.format(**BUDGET) in SYSTEM_PROMPT


def test_a_changed_prompt_needs_a_new_version():
    known = {"1": "b7c603a2e88bacf9eb07ca7a4a8f9aeaa0383451530917bdd7716ec2280d055f"}
    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == known[PROMPT_VERSION]


def test_tool_calls_run_in_order_and_go_back_with_the_vendor_content():
    thinking = {"messages": [{"type": "thinking", "signature": "s"}]}
    episode, requests, _ = _run(
        _calls(("a", "repeat", {"n": 1}), ("b", "repeat", {"n": "bad"}), replay=thinking),
        _calls(("c", "repeat", {"n": 2})),
        _reply("done"),
    )
    assert episode.end_reason == "answered"
    assert [call["arguments"] for call in episode.tool_calls] == [{"n": 1}, {"n": "bad"}, {"n": 2}]
    user, asked, results, asked_again, more = requests[2].messages
    assert asked["replay"] == thinking
    assert [call["id"] for call in asked["tool_calls"]] == ["a", "b"]
    assert [(r["id"], r["ok"]) for r in results["results"]] == [("a", True), ("b", False)]
    assert results["results"][0]["content"] == 'Call index: 0\n"x"'
    assert results["results"][1]["content"].startswith("Call index: 1\nerror (")
    assert [call["id"] for call in asked_again["tool_calls"]] == ["c"]
    assert more["results"] == [{"id": "c", "ok": True, "content": 'Call index: 2\n"xx"'}]
    assert requests[1].messages == (user, asked, results)


def test_a_cut_observation_says_so():
    _, requests, _ = _run(_calls(("a", "repeat", {"n": 50})), _reply("done"), max_observation_chars=10)
    content = requests[1].messages[-1]["results"][0]["content"]
    assert content == 'Call index: 0\n"xxxxxxxxx\n(cut off after 10 characters)'


@pytest.mark.parametrize("reply, name", [
    (_reply("half an ans", stop="max_tokens"), "CutOffReply"),
    (_reply(stop="max_tokens", calls=[("a", "repeat", {"n": 1})]), "CutOffReply"),
    (_reply("I cannot", stop="refusal"), "RefusedReply"),
    (_reply("?", stop="other"), "UnexpectedReply"),
    (_reply("", stop="tool_calls"), "UnexpectedReply"),
    (_reply("42", stop="end", calls=[("a", "repeat", {"n": 1})]), "UnexpectedReply"),
])
def test_a_reply_that_is_not_finished_ends_the_episode_and_runs_nothing(reply, name):
    episode, _, _ = _run(reply)
    assert episode.end_reason == "bad_action"
    assert name in episode.error
    assert episode.tool_calls == ()
    assert episode.final_answer is None


def test_a_blank_answer_is_an_answer():
    episode, _, _ = _run(_reply("  "))
    assert (episode.end_reason, episode.final_answer) == ("answered", "  ")


def test_a_failed_call_ends_the_episode_as_an_agent_error():
    episode, _, agent = _run(BackendError("the x API answered with status 529"))
    assert (episode.end_reason, episode.error) == ("agent_error", "the agent raised BackendError")
    assert agent.failure == "the x API answered with status 529"


def test_only_the_type_of_an_unplanned_error_is_kept():
    episode, _, agent = _run(RuntimeError("secret text"))
    assert episode.end_reason == "agent_error"
    assert agent.failure == "RuntimeError"


def test_one_agent_plays_one_episode():
    agent = ModelAgent(ScriptedBackend(rule=lambda request: _reply("42")))
    assert run_episode(_task(), agent, _registry()).end_reason == "answered"
    again = run_episode(_task(), agent, _registry())
    assert (again.end_reason, agent.failure) == ("agent_error", "RuntimeError")


def test_the_name_holds_the_backend_the_model_and_the_prompt_version():
    assert ModelAgent(ScriptedBackend([])).name == f"scripted:scripted prompt-{PROMPT_VERSION}"
    assert ModelAgent(ScriptedBackend([]), name="mine").name == "mine"


def test_a_whole_episode_through_the_anthropic_adapter(monkeypatch):
    """The seam between agent and adapter: ids, tool results and thinking blocks in the vendor's shape."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    thinking = {"type": "thinking", "thinking": "", "signature": "s"}
    use = {"type": "tool_use", "id": "toolu_1", "name": "repeat", "input": {"n": 1}}
    answers = [([thinking, use], "tool_use"), ([{"type": "text", "text": "42"}], "end_turn")]
    bodies = []

    def transport(url, headers, body, timeout):
        bodies.append(json.loads(body))
        content, stop = answers[len(bodies) - 1]
        return 200, json.dumps({"content": content, "stop_reason": stop, "model": "m-1",
                                "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()

    ledger = UsageLedger()
    agent = ModelAgent(MeteredBackend(AnthropicBackend("m", transport=transport), ledger))
    episode = run_episode(_task(), agent, _registry())
    assert (episode.end_reason, episode.final_answer) == ("answered", "42")
    assert bodies[1]["messages"][1] == {"role": "assistant", "content": [thinking, use]}
    assert bodies[1]["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"
    assert [(e["role"], e["ok"]) for e in ledger.entries] == [("agent", True)] * 2


# The judge


def test_the_judge_sends_the_request_as_it_is_and_returns_the_text():
    backend = ScriptedBackend([_reply('{"reasoning": "r", "score": 4}')])
    judge = ModelJudge(backend)
    assert isinstance(judge, Judge)
    request = relevance_request("q", "ref", "ans", nonce="0" * 16)
    assert json.loads(judge.ask(request)) == {"reasoning": "r", "score": 4}
    sent = backend.requests[0]
    assert (sent.role, sent.system, sent.schema) == ("judge.relevance", request.system, request.schema)
    assert sent.messages == ({"role": "user", "text": request.user},)
    assert judge.name == "scripted:scripted"


@pytest.mark.parametrize("reply, error", [
    (_reply('{"reasoning": "r", "score": 4}', stop="max_tokens"), "judge_error: CutOffReply"),
    (_reply("no", stop="refusal"), "judge_error: RefusedReply"),
    (_reply("no", stop="other"), "judge_error: UnexpectedReply"),
    (BackendError("status 500"), "judge_error: BackendError"),
    (_reply("no"), "bad_reply: the reply is not JSON"),
])
def test_a_judge_that_gives_no_verdict_gives_no_score(reply, error):
    result = judge_relevance(ModelJudge(ScriptedBackend([reply])), "q", "ref", "ans")
    assert (result["score"], result["error"]) == (None, error)


def test_the_output_limit_and_the_name_can_be_set():
    backend = ScriptedBackend([_reply("42"), _reply("{}")])
    run_episode(_task(), ModelAgent(backend, max_output_tokens=11), _registry())
    judge = ModelJudge(backend, name="mine", max_output_tokens=22)
    judge.ask(relevance_request("q", "ref", "ans"))
    assert [request.max_output_tokens for request in backend.requests] == [11, 22]
    assert judge.name == "mine"
