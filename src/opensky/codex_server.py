"""A ChatGPT plan through a warm `codex app-server`, the fast path for the chatgpt bridge.

`codex exec` starts a whole coding agent for every step (about 12 s each, measured).
The app server starts once; each step is one turn on a thread that already holds the
conversation, so a step costs about 2-5 s and only the newest messages are sent.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Protocol

from opensky import __version__
from opensky.bridges import REPLY_RULES, REPLY_SCHEMA, parse_reply, render_lines, render_tools

TURN_TIMEOUT = 120
STARTUP_TIMEOUT = 60
# The same switches as the one-shot bridge: nothing a screen question uses.
FLAGS = ["--enable", "skip_host_skill_discovery"] + [
    arg for feature in ("skill_search", "apps", "plugins", "hooks", "shell_snapshot", "computer_use", "browser_use")
    for arg in ("--disable", feature)
]
PLANNER = (
    "You are the planner inside OpenSky, a desktop assistant. Each message brings the user's request or "
    "the results of the last actions, plus a screenshot. Decide the next UI actions and return them as data; "
    "OpenSky carries them out and shows you the screen again."
)


class Rpc(Protocol):
    def call(self, method: str, params: dict) -> dict: ...
    def turn(self, params: dict) -> str: ...
    def close(self) -> None: ...


class AppServer:
    """JSON-RPC over the stdin and stdout of `codex app-server`."""

    def __init__(self) -> None:
        exe = shutil.which("codex")
        if exe is None:
            raise RuntimeError("codex is not installed")
        self.proc = subprocess.Popen(
            [exe, "app-server", *FLAGS],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.inbox: queue.Queue[dict | None] = queue.Queue()
        self.next_id = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        self.call("initialize", {"clientInfo": {"name": "opensky", "version": __version__}}, STARTUP_TIMEOUT)
        self._send({"method": "initialized"})

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        self.inbox.put(None)  # the server exited

    def _send(self, message: dict) -> None:
        try:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()
        except OSError:
            raise RuntimeError("codex app-server stopped") from None

    def _next(self, timeout: float) -> dict:
        try:
            message = self.inbox.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f"ChatGPT gave no answer in {timeout:.0f} s") from None
        if message is None:
            raise RuntimeError("codex app-server stopped; run `codex login` if you are signed out")
        return message

    def call(self, method: str, params: dict, timeout: float = TURN_TIMEOUT) -> dict:
        with self.lock:
            self.next_id += 1
            request_id = self.next_id
            self._send({"id": request_id, "method": method, "params": params})
            while True:
                message = self._next(timeout)
                if message.get("id") == request_id and "method" not in message:
                    if "error" in message:
                        raise RuntimeError(f"codex {method}: {message['error'].get('message', message['error'])}")
                    return message.get("result") or {}

    def turn(self, params: dict) -> str:
        self.call("turn/start", params)
        reply = ""
        while True:
            message = self._next(TURN_TIMEOUT)
            method, data = message.get("method"), message.get("params") or {}
            if "id" in message and method:  # the server asks for approval; a planner never needs it
                self._send({"id": message["id"], "result": {"decision": "decline"}})
            elif method == "item/completed" and data.get("item", {}).get("type") == "agentMessage":
                reply = data["item"].get("text", "")
            elif method == "turn/completed":
                turn = data.get("turn") or {}
                if turn.get("status") == "failed":
                    raise RuntimeError(f"ChatGPT: {(turn.get('error') or {}).get('message', 'the turn failed')}")
                return reply

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        if sys.platform == "win32":  # `codex` is a .cmd shim: kill() alone would leave node and codex.exe running
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.proc.kill()


@dataclass
class CodexClient:
    """Duck-types `openai.OpenAI` like CliClient, keeping one Codex thread per conversation."""

    backend: object = None
    connect: Callable[[], Rpc] = AppServer
    chat: SimpleNamespace = field(init=False)
    rpc: Rpc | None = field(default=None, init=False)
    thread: str | None = field(default=None, init=False)
    model: str | None = field(default=None, init=False)
    sent: int = field(default=0, init=False)  # messages the thread already holds
    lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def warm(self, model: str | None = None, messages: list[dict] | None = None, tools: list[dict] | None = None) -> None:
        """Start the server ahead of the first task (it takes a few seconds), and the conversation too
        when the agent's instructions are known (another 1.4 s, measured)."""
        with self.lock:
            rpc = self._server()
            if messages is not None and self.thread is None:
                self._start_thread(rpc, model or None, messages, tools or [])

    def _server(self) -> Rpc:
        if self.rpc is None:
            self.rpc = self.connect()
        return self.rpc

    def create(self, model: str | None, messages: list[dict], tools: list[dict] | None = None, **_) -> SimpleNamespace:
        with self.lock:
            try:
                return self._create(model or None, messages, tools or [])
            except RuntimeError:
                self.close()  # start clean on the next step
                raise

    def _create(self, model: str | None, messages: list[dict], tools: list[dict]) -> SimpleNamespace:
        rpc = self._server()
        if self.thread is None or len(messages) < self.sent or model != self.model:  # new chat or new model
            self._start_thread(rpc, model, messages, tools)
        new = [m for m in messages[self.sent:] if m.get("role") != "system"]
        text = "\n".join(render_lines(new)) or "Continue."
        parts: list[dict] = [{"type": "text", "text": text}]
        image = _newest_image_url(new)
        if image:
            parts.append({"type": "image", "url": image})
        reply = rpc.turn({"threadId": self.thread, "input": parts, "outputSchema": REPLY_SCHEMA, "effort": "low"})
        self.sent = len(messages) + 1  # the thread also holds the reply the agent appends next
        return SimpleNamespace(choices=[SimpleNamespace(message=parse_reply(reply))])

    def _start_thread(self, rpc: Rpc, model: str | None, messages: list[dict], tools: list[dict]) -> None:
        system = next((m.get("content") or "" for m in messages if m.get("role") == "system"), "")
        instructions = "\n\n".join([PLANNER, system, render_tools(tools), REPLY_RULES])
        started = rpc.call("thread/start", {
            "ephemeral": True, "sandbox": "read-only", "approvalPolicy": "never", "model": model,
            "cwd": tempfile.gettempdir(), "baseInstructions": instructions,
        })
        self.thread, self.model, self.sent = started["thread"]["id"], model, 0

    def close(self) -> None:
        if self.rpc is not None:
            self.rpc.close()
        self.rpc, self.thread, self.sent = None, None, 0


def _newest_image_url(messages: list[dict]) -> str | None:
    for m in reversed(messages):
        content = m.get("content")
        if isinstance(content, list):
            for part in reversed(content):
                url = (part.get("image_url") or {}).get("url", "") if part.get("type") == "image_url" else ""
                if url.startswith("data:image/"):  # only our own screenshots, never a link to fetch
                    return url
    return None
