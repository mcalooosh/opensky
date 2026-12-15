"""Run the agent on a model the user already pays for, through its own command-line tool.

The agent talks to `client.chat.completions.create(model, messages, tools)`. A CLI
backend answers that same call: it writes the conversation and the newest screenshot
to files, runs the vendor's CLI (signed in with the user's own account), and turns
the JSON it prints back into tool calls. Each run is one stateless request.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

REPLY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["say", "calls", "done"],
    "properties": {
        "say": {"type": "string"},
        "done": {"type": "boolean"},
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "arguments_json"],
                "properties": {"name": {"type": "string"}, "arguments_json": {"type": "string"}},
            },
        },
    },
}

REPLY_RULES = """# How you act
You are the brain of OpenSky, a program that controls this Windows PC for the user. You have no tools of
your own in this session, and you need none: OpenSky carries out every action you list in "calls" on the
real screen, then shows you a new screenshot. Listing a call IS clicking, typing or pointing. Never say you
cannot interact with the screen.

Reply with ONLY one JSON object, no prose and no code fence:
{"say": "<text for the user>", "calls": [{"name": "<action name>", "arguments_json": "<the action's arguments as a JSON object, encoded as a string>"}], "done": <true or false>}
- To act, list one or more calls from the actions above. They run in order.
- Be fast: when these calls will finish the task (open an app, press a shortcut, type the text asked for), set
  "done" to true and put what you did in "say". OpenSky runs them and stops without showing you the screen
  again. Set "done" to false when you need to see the result before the next step.
- When the task is finished, or you need the user, put your answer in "say" and leave "calls" empty.
- Do not run shell commands or read files. Only the listed actions touch the computer."""

Runner = Callable[[list[str], str, Path], str]
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # colours, which some CLIs print even with NO_COLOR


@dataclass(frozen=True)
class CliBackend:
    """One vendor CLI: how to find it, how to call it, and how the user signs in."""

    name: str
    label: str
    exe: str
    default_model: str | None
    sign_in: str  # what the user runs once, in a terminal
    argv: Callable[["CliBackend", Path, Path, str | None], list[str]]
    reads_output_file: bool = False
    client: Callable[["CliBackend"], Any] | None = None  # a faster client than one CLI run per step

    def path(self) -> str | None:
        return shutil.which(self.exe)


def _codex_argv(b: CliBackend, work: Path, image: Path | None, model: str | None) -> list[str]:
    (work / "schema.json").write_text(json.dumps(REPLY_SCHEMA), encoding="utf-8")
    # Codex is a whole coding agent; switch off what a one-shot screen question never uses.
    # Skill discovery alone cost ~9 s a call (measured: 19 s -> 10 s for a one-word reply).
    lean = ["--ignore-user-config", "--ignore-rules", "--enable", "skip_host_skill_discovery"]
    for feature in ("skill_search", "apps", "plugins", "hooks", "shell_snapshot", "computer_use", "browser_use"):
        lean += ["--disable", feature]
    argv = [b.path() or b.exe, "exec", "--skip-git-repo-check", "--ephemeral", "--sandbox", "read-only",
            "--color", "never", *lean, "-c", "model_reasoning_effort=low",
            "--output-schema", str(work / "schema.json"), "-o", str(work / "reply.txt")]
    if model:
        argv += ["-m", model]
    if image:
        argv += ["-i", str(image)]
    return argv + ["-"]  # prompt on stdin


def _opencode_argv(b: CliBackend, work: Path, image: Path | None, model: str | None) -> list[str]:
    argv = [b.path() or b.exe, "run", "-f", str(work / "prompt.txt")]
    if model:
        argv += ["-m", model]
    if image:
        argv += ["-f", str(image)]
    return argv + ["--", "Follow the instructions in the attached prompt.txt. The attached image is the screen."]


def _gemini_argv(b: CliBackend, work: Path, image: Path | None, model: str | None) -> list[str]:
    text = "Follow the instructions in @prompt.txt" + (" The screen is @screen.png" if image else "")
    argv = [b.path() or b.exe, "-p", text]
    return argv + (["-m", model] if model else [])


def _warm_codex(b: CliBackend):
    from opensky.codex_server import CodexClient

    return CodexClient(b)


BACKENDS: dict[str, CliBackend] = {
    b.name: b
    for b in (
        CliBackend("chatgpt", "ChatGPT plan (Codex CLI)", "codex", None, "codex login", _codex_argv,
                   reads_output_file=True, client=_warm_codex),
        CliBackend("opencode", "OpenCode (its Go plan or your providers)", "opencode", None,
                   "opencode auth login", _opencode_argv),
        CliBackend("gemini-cli", "Google account (Gemini CLI)", "gemini", None, "gemini  (sign in with Google once)",
                   _gemini_argv),
    )
}


def render_lines(messages: list[dict]) -> list[str]:
    """The conversation as plain-text lines; images are attached separately."""
    lines: list[str] = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            text = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
            if any(p.get("type") == "image_url" for p in content):
                text += " [screenshot]"
        else:
            text = content or ""
        if role == "system":
            lines += ["# Instructions", text, ""]
        elif role == "user":
            lines += [f"USER: {text}"]
        elif role == "assistant":
            if text:
                lines += [f"YOU SAID: {text}"]
            for c in m.get("tool_calls") or []:
                fn = c["function"]
                lines += [f"YOU CALLED: {fn['name']}({fn['arguments']})"]
        elif role == "tool":
            lines += [f"RESULT: {text}"]
    return lines


def render_tools(tools: list[dict]) -> str:
    lines = ["# Actions OpenSky can do for you"]
    for t in tools:
        fn = t["function"]
        params = json.dumps(fn.get("parameters", {}).get("properties", {}), separators=(",", ":"))
        lines += [f"- {fn['name']}: {fn['description']} Arguments: {params}"]
    lines += ["", "The newest screenshot is attached. Coordinates are pixels in that image."]
    return "\n".join(lines)


def render_prompt(messages: list[dict], tools: list[dict]) -> str:
    """The whole conversation as one plain-text prompt; images are attached separately."""
    # Coding-agent CLIs answer "control the PC" with "I can't" or a made-up "Clicked it."
    # Framed as planning that returns data, they list real actions (tested on Codex).
    lines = [
        "This is a planning task: look at the screenshot and decide the next UI actions, returned as data.",
        "You do not execute anything yourself; OpenSky runs the actions you return.",
        "",
        *render_lines(messages),
        "",
        render_tools(tools),
        "",
        REPLY_RULES,
    ]
    return "\n".join(lines)


def newest_image(messages: list[dict]) -> bytes | None:
    for m in reversed(messages):
        content = m.get("content")
        if isinstance(content, list):
            for p in content:
                if p.get("type") == "image_url":
                    url = p["image_url"]["url"]
                    return base64.b64decode(url.split(",", 1)[1])
    return None


def parse_reply(text: str) -> SimpleNamespace:
    """The CLI's JSON reply as an OpenAI-style message with tool calls."""
    data = _first_json_object(text)
    if data is None:
        return SimpleNamespace(content=text.strip(), tool_calls=[])
    calls = []
    for c in data.get("calls") or []:
        args = c.get("arguments_json", c.get("arguments", {}))
        if not isinstance(args, str):
            args = json.dumps(args)
        calls.append(SimpleNamespace(id=f"call_{uuid.uuid4().hex[:12]}", type="function",
                                     function=SimpleNamespace(name=c.get("name", ""), arguments=args)))
    return SimpleNamespace(content=str(data.get("say") or ""), tool_calls=calls, done=data.get("done") is True)


def _first_json_object(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(obj, dict) and ("calls" in obj or "say" in obj):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None


def run_cli(argv: list[str], stdin: str, cwd: Path, timeout: float = 120) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(argv, input=stdin, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, creationflags=flags,
                              env={**os.environ, "NO_COLOR": "1"})
    except FileNotFoundError:
        raise RuntimeError(f"{argv[0]} is not installed") from None
    except subprocess.TimeoutExpired:
        # Some CLIs retry forever on a refused request (OpenCode's free tier does).
        raise RuntimeError(f"{Path(argv[0]).stem} gave no answer in {timeout:.0f} s") from None
    if proc.returncode != 0:
        raise RuntimeError(f"{argv[0]} failed ({proc.returncode}): {_last_lines(proc.stderr or proc.stdout)}")
    if not proc.stdout.strip():
        # OpenCode exits with 0 when its sign-in has expired; an empty reply would pass for a finished task.
        raise RuntimeError(f"{Path(argv[0]).stem} gave no answer: {_last_lines(proc.stderr) or 'it printed nothing'}")
    return proc.stdout


def _last_lines(text: str, count: int = 3) -> str:
    lines = [line.strip() for line in ANSI.sub("", text).splitlines()]
    return " | ".join([line for line in lines if line][-count:])


@dataclass
class CliClient:
    """Duck-types `openai.OpenAI` for the one call the agent makes."""

    backend: CliBackend
    run: Runner = run_cli
    chat: SimpleNamespace = field(init=False)

    def __post_init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model: str | None, messages: list[dict], tools: list[dict], **_) -> SimpleNamespace:
        with tempfile.TemporaryDirectory(prefix="opensky-") as tmp:
            work = Path(tmp)
            prompt = render_prompt(messages, tools)
            (work / "prompt.txt").write_text(prompt, encoding="utf-8")
            image = None
            png = newest_image(messages)
            if png:
                image = work / "screen.png"
                image.write_bytes(png)
            argv = self.backend.argv(self.backend, work, image, model or self.backend.default_model)
            out = self.run(argv, prompt, work)
            reply = (work / "reply.txt").read_text(encoding="utf-8") if self.backend.reads_output_file else out
        return SimpleNamespace(choices=[SimpleNamespace(message=parse_reply(reply))])
