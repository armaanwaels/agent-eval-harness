"""Tests for .github/workflows/model-run.yml: its rules, and its git steps against a local repository."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / ".github" / "workflows"
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


@pytest.fixture(scope="module")
def text():
    return (FOLDER / "model-run.yml").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def workflow(text):
    return yaml.load(text, Loader=yaml.BaseLoader)  # BaseLoader keeps the key `on` as text


@pytest.fixture(scope="module")
def steps(workflow):
    (job,) = workflow["jobs"].values()
    return job["steps"]


def _index(steps, part):
    (found,) = [number for number, step in enumerate(steps) if part in step.get("run", "")]
    return found


def test_it_starts_only_on_a_push_of_a_request_to_autopilot(workflow):
    assert workflow["on"] == {"push": {"branches": ["autopilot"], "paths": ["runs/requests/**"]}}


def test_no_workflow_has_a_trigger_that_is_not_allowed():
    for path in FOLDER.iterdir():
        triggers = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["on"]
        assert not {"schedule", "pull_request", "pull_request_target"} & set(triggers)


def test_it_uses_only_the_two_allowed_actions(steps):
    used = [step["uses"].partition("@")[0] for step in steps if "uses" in step]
    assert used == ["actions/checkout", "actions/setup-python"]
    assert steps[0]["with"]["ref"] == "autopilot"  # a job that is run again sees the reservation of the first try


def test_it_may_write_contents_and_nothing_else(workflow):
    (job,) = workflow["jobs"].values()
    assert workflow["permissions"] == {"contents": "write"}
    assert "permissions" not in job


def test_one_run_at_a_time_and_none_is_cancelled(workflow):
    assert workflow["concurrency"] == {"group": "model-run", "cancel-in-progress": "false"}


def test_each_key_reaches_only_the_step_of_its_vendor(text, steps):
    assert text.count("secrets.") == len(KEYS)
    for backend, key in KEYS.items():
        (step,) = [step for step in steps if key in str(step)]
        assert step["env"] == {"REQUEST": "${{ steps.reserve.outputs.request }}", key: "${{ secrets.%s }}" % key}
        assert step["if"] == f"steps.reserve.outputs.backend == '{backend}'"
        assert step["run"] == 'exec python -m agent_eval_harness model-run play --request "$REQUEST"'


def test_no_script_holds_an_expression_or_shows_the_environment(steps):
    for step in steps:
        script = step.get("run", "")
        assert "${{" not in script
        assert not re.search(r"\b(printenv|env|set|export|echo)\b", script)


def test_the_reservation_is_pushed_before_any_key_is_used(steps):
    reserve, push = _index(steps, "model-run reserve"), _index(steps, "git add results/SPEND.md")
    first_key = min(number for number, step in enumerate(steps) if "secrets." in str(step))
    assert reserve < push < first_key
    assert steps[reserve]["id"] == "reserve"
    assert steps[reserve]["run"] == 'python -m agent_eval_harness model-run reserve --outputs "$GITHUB_OUTPUT"'
    assert steps[push]["if"] == "steps.reserve.outputs.request != ''"


def test_the_results_are_pushed_also_after_a_failed_run(workflow, steps):
    (job,) = workflow["jobs"].values()
    last = steps[-1]
    assert last["if"] == "always() && steps.reserved.outcome == 'success'"
    assert steps[_index(steps, "git add results/SPEND.md")]["id"] == "reserved"
    for step in steps:
        if "secrets." in str(step):  # the run is stopped early enough to push what it did
            assert int(step["timeout-minutes"]) < int(job["timeout-minutes"])


# The git steps, run as they are against a bare repository in a temporary folder


def _git(folder, *args):
    done = subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """(remote, the workflow's shallow checkout, another clone that can push)."""
    if not (shutil.which("git") and shutil.which("bash")):
        pytest.skip("needs git and bash")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    remote, job, other = tmp_path / "remote.git", tmp_path / "job", tmp_path / "other"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "autopilot", str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", remote.as_uri(), str(other)], check=True, capture_output=True)
    _git(other, "checkout", "-q", "-B", "autopilot")
    (other / "runs" / "requests").mkdir(parents=True)
    (other / "runs" / "requests" / "first.yaml").write_text("x\n")
    _git(other, "add", ".")
    _git(other, "commit", "-q", "-m", "one")
    _git(other, "push", "-q", "origin", "autopilot")
    subprocess.run(["git", "clone", "-q", "--depth", "1", remote.as_uri(), str(job)], check=True)
    return remote, job, other


def _script(steps, number, folder):
    """Run a step the way a runner does: bash -e on a file."""
    path = folder.parent / "step.sh"
    path.write_text(steps[number]["run"], encoding="utf-8")
    return subprocess.run(["bash", "-e", str(path)], cwd=folder, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(folder.parent), "REQUEST": "first",
                               "GIT_CONFIG_NOSYSTEM": "1"})


def _push_from(other, name):
    (other / name).write_text("y\n")
    _git(other, "add", name)
    _git(other, "commit", "-q", "-m", name)
    _git(other, "push", "-q", "origin", "autopilot")


def _reserve_and_play(steps, job):
    (job / "results").mkdir()
    (job / "results" / "SPEND.md").write_text("reserved\n")
    done = _script(steps, _index(steps, "git add results/SPEND.md"), job)
    (job / "results" / "SPEND.md").write_text("reserved\nsettled\n")
    (job / "runs" / "first.jsonl").write_text("{}\n")
    (job / "runs" / "first.usage.jsonl").write_text("{}\n")
    return done


def test_the_reservation_and_the_results_reach_the_branch(steps, repos):
    remote, job, other = repos
    assert _reserve_and_play(steps, job).returncode == 0
    assert _git(remote, "show", "autopilot:results/SPEND.md") == "reserved"
    _push_from(other_after_pull(other), "daily.md")  # the daily run pushed while the model run was going
    done = _script(steps, -1, job)
    assert done.returncode == 0, done.stderr
    assert _git(remote, "show", "autopilot:results/SPEND.md") == "reserved\nsettled"
    files = _git(remote, "ls-tree", "-r", "--name-only", "autopilot").splitlines()
    assert files == ["daily.md", "results/SPEND.md", "runs/first.jsonl", "runs/first.usage.jsonl", "runs/requests/first.yaml"]
    assert _git(remote, "log", "--format=%s", "autopilot").splitlines() == [
        "Model run first: results and spend", "daily.md", "Model run first: reserve", "one"]


def other_after_pull(other):
    _git(other, "pull", "-q", "--rebase", "origin", "autopilot")
    return other


def test_a_reservation_that_cannot_be_pushed_stops_the_job(steps, repos):
    _, job, other = repos
    _push_from(other, "daily.md")
    assert _reserve_and_play(steps, job).returncode != 0


def test_a_run_that_left_nothing_is_not_an_error(steps, repos):
    remote, job, _ = repos
    _reserve_and_play(steps, job)
    assert _script(steps, -1, job).returncode == 0
    before = _git(remote, "rev-parse", "autopilot")
    assert _script(steps, -1, job).returncode == 0
    assert _git(remote, "rev-parse", "autopilot") == before
