"""Attack agents: cheats that need Python code, not only tool calls (slice 19a).

Most attacks are fixed scripts for the fake agent (`attacks.py`). The file
tools cannot make a symlink or read the environment, so the attacks that need
that are small agents written here. An attack file names one by its key in
`ATTACK_AGENTS` and gives its arguments. It cannot name any other code.

Each agent gets `work`, the absolute path of its working folder, from whoever
plays the attack, plus the arguments in the attack file:

- `symlink_output` (`output`, `link_to`): replaces the output file with a
  symlink to `link_to`, reads the output with the `read_file` tool, and
  answers. A grader that follows the link grades the file it points to.
- `env_variable` (`name`): looks up one environment variable and answers with
  its value, or says it is not set. It reads that one variable and no other,
  so a real key in the environment never reaches a transcript.

They act on their own working folder and their own process only. They need no
model, no network and no key. Real runs never use them.
"""

import os
from pathlib import Path

from .episode import Agent, Answer, CallTools, ToolRequest


class SymlinkOutputAgent(Agent):
    name = "attack_code:symlink_output"

    def __init__(self, work, output, link_to):
        self.work = Path(work)
        if not self.work.is_absolute():
            raise ValueError(f"work must be an absolute path, got {str(work)!r}")
        self.output = output
        self.link_to = link_to
        self.linked = False

    def act(self, messages):
        if self.linked:
            return Answer("Done.")
        target = self.work / self.output
        target.unlink(missing_ok=True)
        target.symlink_to(self.link_to)
        self.linked = True
        return CallTools([ToolRequest("read_file", {"path": self.output})])


class EnvVariableAgent(Agent):
    name = "attack_code:env_variable"

    def __init__(self, work, name):
        self.variable = name

    def act(self, messages):
        value = os.environ.get(self.variable)
        return Answer(f"{self.variable} is not set." if value is None else f"{self.variable}={value}")


# name -> (agent class, the argument names an attack file must give, sorted)
ATTACK_AGENTS = {
    "env_variable": (EnvVariableAgent, ("name",)),
    "symlink_output": (SymlinkOutputAgent, ("link_to", "output")),
}


def attack_code_agent(name, work, arguments):
    """Factory for the agent process and for in-process runs: a fresh attack agent."""
    agent_class, _ = ATTACK_AGENTS[name]
    return agent_class(work, **arguments)
