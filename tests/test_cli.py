import sys
from types import SimpleNamespace

import pytest

from conftest import make_shot
from opensky.bridges import BACKENDS, CliClient
from opensky.cli import main
from opensky.codex_server import CodexClient
from opensky.config import load_config

PONG = '{"say": "pong", "calls": []}'


class FakeServer:
    """Stands in for `codex app-server`."""

    closed = False

    def call(self, method, params):
        return {"thread": {"id": "t1"}}

    def turn(self, params):
        return PONG

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def own_machine(monkeypatch, tmp_path):
    """A config folder of its own, and no real screen or mouse."""
    monkeypatch.setenv("OPENSKY_HOME", str(tmp_path))
    for var in ("OPENSKY_PROVIDER", "OPENSKY_MODEL", "OPENSKY_BASE_URL", "OPENSKY_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("opensky.screen.capture", lambda *a: make_shot())
    monkeypatch.setattr("opensky.screen.enable_dpi_awareness", lambda: None)
    monkeypatch.setitem(sys.modules, "pyautogui", SimpleNamespace(size=lambda: (100, 50)))


def installed(monkeypatch, *exes):
    monkeypatch.setattr("opensky.bridges.shutil.which", lambda exe: f"/bin/{exe}" if exe in exes else None)


@pytest.mark.parametrize("provider", sorted(BACKENDS))
def test_init_accepts_a_plan_and_says_how_to_sign_in(provider, capsys):
    assert main(["init", "--provider", provider]) == 0
    assert load_config().provider == provider
    out = capsys.readouterr().out
    assert BACKENDS[provider].sign_in in out
    assert "environment variable" not in out


def test_init_still_names_the_key_variable_for_an_api_provider(capsys):
    assert main(["init", "--provider", "gemini"]) == 0
    assert "GEMINI_API_KEY" in capsys.readouterr().out


def test_doctor_pings_a_plan_through_its_cli(monkeypatch, capsys):
    installed(monkeypatch, "opencode")
    monkeypatch.setattr("opensky.llm.make_client",
                        lambda cfg: CliClient(BACKENDS["opencode"], run=lambda argv, stdin, cwd: PONG))
    main(["init", "--provider", "opencode"])
    assert main(["doctor", "--ping"]) == 0
    assert "model responds  (pong)" in capsys.readouterr().out


def test_doctor_fails_when_the_cli_answers_nothing(monkeypatch, capsys):
    # OpenCode exits with 0 and prints nothing when its sign-in has expired
    installed(monkeypatch, "opencode")
    monkeypatch.setattr("opensky.llm.make_client",
                        lambda cfg: CliClient(BACKENDS["opencode"], run=lambda argv, stdin, cwd: ""))
    main(["init", "--provider", "opencode"])
    assert main(["doctor", "--ping"]) == 1
    assert "opencode sent an empty reply" in capsys.readouterr().out


def test_doctor_pings_the_chatgpt_plan_and_closes_its_server(monkeypatch, capsys):
    installed(monkeypatch, "codex")
    server = FakeServer()
    monkeypatch.setattr("opensky.llm.make_client", lambda cfg: CodexClient(connect=lambda: server))
    main(["init", "--provider", "chatgpt"])
    assert main(["doctor", "--ping"]) == 0
    assert "model responds  (pong)" in capsys.readouterr().out
    assert server.closed  # nothing is left running after the check


def test_doctor_says_when_the_plan_s_cli_is_missing(monkeypatch, capsys):
    installed(monkeypatch)
    main(["init", "--provider", "chatgpt"])
    assert main(["doctor"]) == 1
    assert "codex is not installed" in capsys.readouterr().out
