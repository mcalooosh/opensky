import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import make_shot

from opensky.agent import Agent
from opensky.bridges import BACKENDS, CliClient, parse_reply
from opensky.config import Config
from opensky.llm import make_client
from opensky.tools import ToolBox


class FakeCli:
    """Stands in for a vendor CLI: records what it was given, prints scripted replies."""

    def __init__(self, replies, to_file=False):
        self.replies = list(replies)
        self.to_file = to_file
        self.seen = []

    def __call__(self, argv, stdin, cwd: Path):
        images = [a for a in argv if a.endswith(".png")]
        self.seen.append({
            "argv": argv,
            "prompt": (cwd / "prompt.txt").read_text(encoding="utf-8"),
            "image_bytes": Path(images[0]).read_bytes()[:8] if images else None,
        })
        text = self.replies.pop(0)
        if self.to_file:
            (cwd / "reply.txt").write_text(text, encoding="utf-8")
            return "progress noise the agent must ignore"
        return text


def run_agent(backend_name, replies, executor, to_file=False):
    cli = FakeCli(replies, to_file=to_file)
    box = ToolBox(executor, capture=make_shot, sleep=lambda s: None)
    agent = Agent(CliClient(BACKENDS[backend_name], run=cli), None, box)
    return agent.run("open the compose window"), cli


def test_cli_model_drives_the_agent(executor):
    click = json.dumps({"say": "", "calls": [{"name": "click", "arguments_json": json.dumps({"x": 10, "y": 20})}]})
    answer, cli = run_agent("opencode", [click, json.dumps({"say": "Compose is open.", "calls": []})], executor)

    assert answer == "Compose is open."
    assert executor.calls == [("click", 20, 40, "left", 1)]  # screenshot scale 2.0
    first = cli.seen[0]
    assert first["image_bytes"] == b"\x89PNG\r\n\x1a\n"  # the screen goes along as a real PNG
    assert "open the compose window" in first["prompt"]
    assert "- click:" in first["prompt"]
    assert "YOU CALLED: click" in cli.seen[1]["prompt"]  # the next turn sees what it did


def test_reply_read_from_output_file(executor):
    answer, _ = run_agent("chatgpt", [json.dumps({"say": "Nothing to do.", "calls": []})], executor, to_file=True)
    assert answer == "Nothing to do."


def test_json_wrapped_in_prose_or_fences(executor):
    fenced = 'Sure.\n```json\n{"say": "", "calls": [{"name": "press_keys", "arguments_json": "{\\"keys\\": [\\"ctrl\\", \\"n\\"]}"}]}\n```'
    answer, _ = run_agent("opencode", [fenced, "All done, no JSON here."], executor)
    assert executor.calls == [("press", ("ctrl", "n"))]
    assert answer == "All done, no JSON here."


def test_a_reply_can_say_its_actions_finish_the_task():
    finished = parse_reply('{"say": "Opened it.", "calls": [{"name": "click", "arguments_json": "{}"}], "done": true}')
    assert finished.done is True
    assert parse_reply('{"say": "Looking.", "calls": []}').done is False  # older replies without the field


def test_a_cli_that_fails_quietly_is_an_error_not_a_finished_task(executor):
    # What OpenCode does when its sign-in has expired: exit code 0, nothing on stdout, the reason on stderr.
    script = r"import sys; sys.stderr.write('\x1b[0m> build\n\n\x1b[91mError: \x1b[0mToken refresh failed: 401\n')"
    backend = replace(BACKENDS["opencode"], argv=lambda *_: [sys.executable, "-c", script])
    agent = Agent(CliClient(backend), None, ToolBox(executor, capture=make_shot, sleep=lambda s: None))

    with pytest.raises(RuntimeError, match=r"gave no answer: > build \| Error: Token refresh failed: 401$"):
        agent.run("open my email")


def test_subscription_provider_needs_no_key_or_model():
    cfg = Config(provider="chatgpt")
    _, model, _ = cfg.resolve()
    assert model == ""
    from opensky.codex_server import CodexClient

    assert isinstance(make_client(cfg), CodexClient)  # warm app-server, started on first use
    assert isinstance(make_client(Config(provider="opencode")), CliClient)
