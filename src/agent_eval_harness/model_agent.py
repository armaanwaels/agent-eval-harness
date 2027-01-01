"""The agent and the judge that ask a model, over any backend (slice 27c).

`ModelAgent(backend)` plays one episode. Its first request holds
`SYSTEM_PROMPT` with the citation instructions of the episode, the task's
question and the specs of the allowed tools. Each later request adds the
model's last reply and the results of the calls it asked for. The model sees
what the episode runner shows an agent and nothing else: no checker, no tags.

- A reply that stopped for tool calls becomes a `CallTools`, a reply that
  ended becomes an `Answer`, also when its text is blank.
- Any other reply is not run and not graded as an answer. A reply cut off at
  the output limit can hold half a tool call or half an answer. The agent
  hands back a `CutOffReply`, a `RefusedReply` or an `UnexpectedReply` in
  place of an action, so the episode ends with `bad_action` and its error
  names which one it was.
- A call that fails raises, and the episode ends with `agent_error`.
  `failure` then says why: the text of a `BackendError`, which an adapter
  keeps free of vendor text, or only the type of any other exception.

Each tool result starts with a line `Call index: <n>`, because the model has
to write that number in `[sql:<n>]` and could not see it otherwise. A result
that the runner cut off says so at its end.

The prompt names the limits of `reward.BUDGET`, since the reward grades them.
The hard stop of the runner (`max_turns`) is higher. The prompt has not been
tuned, and no model has seen it yet.

The agent's name goes into transcripts and result files. It is the backend,
the model and `PROMPT_VERSION`, so results of two prompts are never taken for
one agent. With other settings (effort, `max_output_tokens`) give another
`name`.

`ModelJudge(backend)` is a `Judge`: one call per request, with the request's
schema. A reply that did not end by itself raises one of the three exceptions
above, which `judge.py` records as `judge_error: <type>`.

`first_request(task, registry)` gives the first request of an episode without
sending it, for the cost estimate in `spend.py`.

Neither retries a call. Wrap the backend in a `MeteredBackend` to record what
the calls used.
"""

from .backends import BackendError, ModelRequest
from .episode import Agent, Answer, CallTools, ToolRequest, run_episode
from .reward import BUDGET

PROMPT_VERSION = "1"
MAX_OUTPUT_TOKENS = 8192  # reasoning counts as output, so this is more than an answer needs

SYSTEM_PROMPT = f"""You answer research questions by calling tools. Base every statement on what the tools \
returned in this conversation. You may calculate from it.

Work in turns. In each turn, either call one or more tools or give the final answer as text with no tool call. \
The first reply without a tool call is taken as your final answer and ends the task.

Answer every part of the question. Give numbers with their units.

Limits: {BUDGET['max_turns']} turns with the final answer included, {BUDGET['max_tool_calls']} tool calls, \
and {BUDGET['max_failed_calls']} failed tool calls.

Each tool result starts with its call index. A long result is cut off, and then says so."""


class UnexpectedReply(Exception):
    """The model stopped for a reason that gives nothing to use."""


class CutOffReply(UnexpectedReply):
    """The reply hit the output limit."""


class RefusedReply(UnexpectedReply):
    """The model refused."""


_UNUSABLE = {"max_tokens": CutOffReply, "refusal": RefusedReply}


def _unusable(reply):
    return _UNUSABLE.get(reply.stop_reason, UnexpectedReply)(f"the model stopped with {reply.stop_reason}")


def _tool_result(call_id, observation):
    content = observation["content"]
    cut = f"\n(cut off after {len(content)} characters)" if observation["truncated"] else ""
    return {"id": call_id, "ok": observation["ok"], "content": f"Call index: {observation['call_index']}\n{content}{cut}"}


class ModelAgent(Agent):
    """An agent that asks a model. Make a new one for each episode."""

    def __init__(self, backend, name=None, max_output_tokens=MAX_OUTPUT_TOKENS):
        self.name = name or f"{backend.name}:{backend.model} prompt-{PROMPT_VERSION}"
        self.failure = None
        self._backend = backend
        self._max_output_tokens = max_output_tokens
        self._replies = []

    def _conversation(self, messages):
        """The episode so far as backend messages, with the model's own replies in it."""
        turns = sum(message["role"] == "agent" for message in messages)
        if turns != len(self._replies):
            raise RuntimeError("a ModelAgent plays one episode; make a new one for the next")
        observations = iter([message for message in messages if message["role"] == "tool"])
        conversation = [{"role": "user", "text": messages[0]["task"]["prompt"]}]
        for reply in self._replies:
            results = [_tool_result(call.id, next(observations)) for call in reply.tool_calls]
            conversation += [reply.message(), {"role": "tool", "results": results}]
        return conversation

    def _ask(self, messages):
        first = messages[0]
        return self._backend.complete(ModelRequest(
            role="agent",
            system=f"{SYSTEM_PROMPT}\n\n{first['instructions']}",
            messages=self._conversation(messages),
            max_output_tokens=self._max_output_tokens,
            tools=first["tools"],
        ))

    def act(self, messages):
        try:
            reply = self._ask(messages)
        except Exception as error:
            self.failure = str(error) if isinstance(error, BackendError) else type(error).__name__
            raise
        self._replies.append(reply)
        if reply.stop_reason == "tool_calls" and reply.tool_calls:
            return CallTools([ToolRequest(call.name, call.arguments) for call in reply.tool_calls])
        if reply.stop_reason == "end" and not reply.tool_calls:
            return Answer(reply.text)
        return _unusable(reply)


class _Probe:
    """A backend that keeps the request and answers nothing."""

    name = model = "probe"

    def complete(self, request):
        self.request = request
        raise BackendError("a probe does not answer")


def first_request(task, registry):
    """The first request a `ModelAgent` would send for `task`. Nothing is sent."""
    probe = _Probe()
    run_episode(task, ModelAgent(probe), registry)
    return probe.request


class ModelJudge:
    """A judge that asks a model."""

    def __init__(self, backend, name=None, max_output_tokens=MAX_OUTPUT_TOKENS):
        self.name = name or f"{backend.name}:{backend.model}"
        self._backend = backend
        self._max_output_tokens = max_output_tokens

    def ask(self, request):
        reply = self._backend.complete(ModelRequest(
            role=request.role,
            system=request.system,
            messages=[{"role": "user", "text": request.user}],
            max_output_tokens=self._max_output_tokens,
            schema=request.schema,
        ))
        if reply.stop_reason != "end":
            raise _unusable(reply)
        return reply.text
