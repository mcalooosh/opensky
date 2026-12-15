"""OpenSky's engine: the agent, screen, input and settings, driven over stdin/stdout.

The desktop shell (Electron) starts `opensky engine` and talks to it in JSON lines.

Shell -> engine, one object per line: {"type": "<command>", "id"?: n, ...fields}
A command with an "id" gets {"type": "reply", "id": n, "ok": true, "result": ...}
or {"type": "reply", "id": n, "ok": false, "error": "..."}.

Engine -> shell events: ready, summon, toggle, status, tool, say, error, overlay,
working, confirm, finished, recording, transcript. Overlay coordinates are physical
screen pixels of the primary display.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from urllib.parse import urlparse
from typing import Any, Callable

from opensky import __version__, secrets
from opensky.bridges import BACKENDS
from opensky.config import PRESETS, Config, load_config, save_config

log = logging.getLogger("opensky.engine")

Emit = Callable[[dict], None]
CONFIRM_TIMEOUT = 120
LOCAL_PROVIDERS = ("ollama", "lmstudio")

KEY_HELP = {
    "openai": "platform.openai.com/api-keys",
    "anthropic": "console.anthropic.com/settings/keys",
    "gemini": "aistudio.google.com/apikey  (free tier)",
    "openrouter": "openrouter.ai/keys",
    "xai": "console.x.ai",
    "groq": "console.groq.com/keys",
    "mistral": "console.mistral.ai/api-keys",
    "together": "api.together.ai/settings/api-keys",
    "ollama": "No key: run `ollama serve`",
    "lmstudio": "No key: start the local server in LM Studio",
}
LABELS = {
    "openai": "OpenAI", "anthropic": "Anthropic (Claude)", "gemini": "Google Gemini", "xai": "xAI Grok",
    "groq": "Groq", "mistral": "Mistral", "together": "Together AI", "openrouter": "OpenRouter",
    "ollama": "Ollama (on this PC)", "lmstudio": "LM Studio (on this PC)",
}
def _base_url(value) -> str | None:
    """A provider endpoint: http(s) only, since the key is sent there."""
    url = str(value or "").strip()
    if not url:
        return None
    if urlparse(url).scheme not in ("http", "https") or not urlparse(url).netloc:
        raise ValueError("Base URL must start with http:// or https://")
    return url


MODIFIERS = {"<ctrl>", "<alt>", "<shift>", "<cmd>"}


def _hotkey(value) -> str:
    """A global shortcut in pynput form, such as <ctrl>+<alt>+o, with a modifier and a key."""
    from pynput import keyboard

    hotkey = str(value or "").strip().lower()
    parts = hotkey.split("+")
    if not (MODIFIERS & set(parts)) or not (set(parts) - MODIFIERS):
        raise ValueError("The shortcut needs a modifier (Ctrl, Alt, Shift or Win) and one other key")
    try:
        keyboard.HotKey.parse(hotkey)
    except ValueError:
        raise ValueError(f"Not a key combination: {value}") from None
    return hotkey


def _speed(value, default: float) -> float:
    try:
        return min(max(float(value), 0.0), 2.0)
    except (TypeError, ValueError):
        return default


MAX_INSTRUCTIONS = 4000
MIC_STALL_SECONDS = 3.0  # an open microphone sends sound 20 times a second; this long without any, it is gone
AWAKE_SECONDS = 10  # after "Sky" alone, or the shortcut, the next sentence needs no wake word
WAKE = re.compile(r"^\s*(?:(?:hey|hi|ok|okay)[\s,]+)?(?:open\s*sky|sky|skye|skai|skies)\b[\s,.!?:;-]*(.*)$", re.I | re.S)
YES = re.compile(r"^\s*(?:yes|yeah|yep|yup|allow|do it|go ahead|sure|okay|ok|confirm|approve)\b", re.I)
NO = re.compile(r"^\s*(?:no|nope|deny|don't|do not|stop|cancel|wait)\b", re.I)
# Closing OpenSky itself names it, so "quit" or "close the tab" never closes the app.
QUIT = re.compile(r"^\s*(?:(?:hey|hi|ok|okay)[\s,]+)?(?:"
                  r"(?:open\s*sky|sky)[\s,]+(?:please\s+)?(?:quit|exit|shut\s+down|close\s+yourself|turn\s+off)"
                  r"|(?:please\s+)?(?:quit|exit|close|shut\s+down|turn\s+off)\s+open\s*sky"
                  r")[\s.!]*$", re.I)


def _instructions(value) -> str:
    text = str(value or "").strip()
    if len(text) > MAX_INSTRUCTIONS:
        raise ValueError(f"custom instructions are limited to {MAX_INSTRUCTIONS} characters")
    return text


SETTABLE = ("provider", "model", "base_url", "mouse_speed", "confirm_all_actions", "grab_selection", "wake_word",
            "instructions")


def providers() -> list[dict]:
    """Every provider the settings screen offers, plans first."""
    out = []
    for b in BACKENDS.values():
        out.append({"id": b.name, "label": b.label, "kind": "plan", "default_model": b.default_model or "",
                    "installed": b.path() is not None, "sign_in": b.sign_in, "has_key": False, "help": ""})
    for pid, (base, model, _) in sorted(PRESETS.items(), key=lambda kv: LABELS.get(kv[0], kv[0])):
        kind = "local" if pid in LOCAL_PROVIDERS else "api"
        out.append({"id": pid, "label": LABELS.get(pid, pid), "kind": kind, "default_model": model or "",
                    "base_url": base, "installed": True, "sign_in": "", "help": KEY_HELP.get(pid, ""),
                    "has_key": bool(secrets.get_key(pid))})
    return out


def is_ready(cfg: Config) -> bool:
    """True when the chosen provider can answer: a signed-in CLI, a local server, or a key."""
    if cfg.provider in BACKENDS:
        return BACKENDS[cfg.provider].path() is not None
    try:
        _, _, key = cfg.resolve()
    except ValueError:
        return False
    return key != "not-needed" or cfg.provider in LOCAL_PROVIDERS or bool(cfg.base_url)


@dataclass
class Engine:
    cfg: Config
    emit: Emit
    make_agent: Callable[["Engine"], Any]  # builds an Agent wired to this engine
    save: Callable[[Config], Any] = save_config
    on_saved: Callable[[Config], Any] = lambda cfg: None  # e.g. re-register the hotkey
    quick: Callable[[str], str | None] = lambda text: None  # answers simple commands without the model
    recorder: Any = None  # voice.Recorder, or None when there is no microphone support
    transcribe: Callable[[bytes], str] | None = None
    recording: bool = False
    awake_until: float = 0.0  # until then a sentence needs no wake word
    asking: bool = False  # a review is waiting for Allow or Deny
    muted: bool = False  # the user turned the microphone off: keep it off
    mic_error: str | None = None  # why the microphone last failed to open, reported once
    early: tuple[int, Future] | None = None  # a transcript started at the speaker's last pause, and its version
    agent: Any = None
    running: bool = False
    context: dict = field(default_factory=dict)
    _confirm: threading.Event = field(default_factory=threading.Event)
    _confirm_ok: bool = False

    # -- protocol --------------------------------------------------------------

    def handle_line(self, line: str) -> None:
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
                raise ValueError("expected an object with a string 'type'")
        except (json.JSONDecodeError, ValueError) as e:
            self.emit({"type": "error", "text": f"Bad message: {e}"})
            return
        handler = COMMANDS.get(msg["type"])
        msg_id = msg.get("id")
        try:
            if handler is None:
                raise ValueError(f"unknown command {msg['type']!r}")
            result = handler(self, msg)
            if msg_id is not None:
                self.emit({"type": "reply", "id": msg_id, "ok": True, "result": result})
        except Exception as e:  # the shell shows it; the engine keeps running
            log.exception("command %s failed", msg.get("type"))
            if msg_id is not None:
                self.emit({"type": "reply", "id": msg_id, "ok": False, "error": str(e)})
            else:
                self.emit({"type": "error", "text": str(e)})

    def on_agent_event(self, kind: str, text: str) -> None:
        kinds = {"assistant": "say", "answer": None}
        kind = kinds.get(kind, kind)
        if kind:
            self.emit({"type": kind, "text": text})

    # -- commands ----------------------------------------------------------------

    def hello(self, _msg: dict) -> dict:
        return {"version": __version__, "ready": is_ready(self.cfg), "voice": self.recorder is not None,
                "listening": self.recording}

    def get_settings(self, _msg: dict) -> dict:
        return {"config": {k: getattr(self.cfg, k) for k in SETTABLE}, "hotkey": self.cfg.hotkey, "providers": providers(),
                "ready": is_ready(self.cfg)}

    def save_settings(self, msg: dict) -> dict:
        provider = msg.get("provider")
        if provider not in PRESETS and provider not in BACKENDS:
            raise ValueError(f"unknown provider {provider!r}")
        cfg = self.cfg
        changes = {  # every field is checked before any of them changes
            "provider": provider,
            "hotkey": _hotkey(msg["hotkey"]) if msg.get("hotkey") else cfg.hotkey,
            "model": (msg.get("model") or "").strip() or None,
            "base_url": _base_url(msg.get("base_url")),
            "mouse_speed": _speed(msg.get("mouse_speed", cfg.mouse_speed), cfg.mouse_speed),
            "confirm_all_actions": bool(msg.get("confirm_all_actions", cfg.confirm_all_actions)),
            "grab_selection": bool(msg.get("grab_selection", cfg.grab_selection)),
            "wake_word": bool(msg.get("wake_word", cfg.wake_word)),
            "instructions": _instructions(msg.get("instructions", cfg.instructions)),
        }
        for name, value in changes.items():
            setattr(cfg, name, value)
        key = (msg.get("api_key") or "").strip()
        if key and provider in PRESETS:
            secrets.set_key(provider, key)
        self.save(self.cfg)
        self.on_saved(self.cfg)
        old, self.agent = self.agent, None  # rebuilt with the new provider
        if not self.running:  # a running task keeps its client until it finishes
            if old is not None:
                getattr(old.client, "close", lambda: None)()
            self.prewarm()
        return {"ready": is_ready(self.cfg)}

    def prewarm(self) -> None:
        """Build the agent now and let a slow client (a CLI server) start before the first task."""
        if self.agent is None and is_ready(self.cfg):
            self.agent = self.make_agent(self)
        warm = getattr(getattr(self.agent, "client", None), "warm", None)
        if warm is not None:
            agent = self.agent
            ahead = lambda: warm(agent.model, agent.messages, agent.toolbox.schemas())  # noqa: E731
            threading.Thread(target=_quietly, args=(ahead,), daemon=True).start()

    def list_models(self, msg: dict) -> list[str]:
        from opensky.llm import list_models

        provider = msg.get("provider")
        if provider in BACKENDS or provider not in PRESETS:
            return []
        base = _base_url(msg.get("base_url")) or PRESETS[provider][0]
        key = (msg.get("api_key") or "").strip() or secrets.get_key(provider) or ""
        return list_models(base, key)

    def run_task(self, msg: dict) -> None:
        text = str(msg.get("text", "")).strip()
        if not text:
            return
        if self.running:  # said or typed mid-task: it steers the task under way
            self.agent.steer(text)
            self.emit({"type": "status", "text": "Got it"})
            return
        answer = self.quick(text)
        if answer is not None:
            self.emit({"type": "finished", "answer": answer})
            return
        if not is_ready(self.cfg):
            self.emit({"type": "status", "text": "Choose a model in Settings first"})
            self.emit({"type": "finished", "answer": ""})
            return
        if self.agent is None:
            self.agent = self.make_agent(self)
        self.running = True
        self.emit({"type": "working", "on": True})
        context = {k: v for k, v in self.context.items() if k in ("window", "selection")}
        self.context.pop("selection", None)  # only send the selection once
        threading.Thread(target=self._work, args=(text, context), daemon=True).start()

    def _work(self, text: str, context: dict) -> None:
        started = time.monotonic()
        log.info("task: %s", text)
        try:
            answer = self.agent.run(text, context)
        except Exception as e:
            log.exception("task failed")
            answer = f"Something went wrong: {e}"
        log.info("answer after %.1f s: %s", time.monotonic() - started, answer)
        self.running = False
        self.emit({"type": "working", "on": False})
        self.emit({"type": "finished", "answer": answer})

    def stop(self, msg: dict) -> None:
        if not self.running or self.agent is None:
            return
        self.agent.stop()
        self._confirm_ok = False
        self._confirm.set()
        self.emit({"type": "status", "text": msg.get("why") or "Stopped"})

    def confirm_answer(self, msg: dict) -> None:
        self._confirm_ok = bool(msg.get("ok"))
        self._confirm.set()

    def voice_start(self, _msg: dict) -> None:
        """The mic button or the shortcut: listen, and take the next sentence as meant for OpenSky."""
        self.wake()
        self.listen()

    def wake(self) -> None:
        self.awake_until = time.monotonic() + AWAKE_SECONDS

    def listen(self) -> None:
        """Open the microphone for good: every sentence is heard until the user mutes it."""
        self.muted = False
        if self.recording:
            return
        if self.recorder is None or self.transcribe is None:
            self.emit({"type": "status", "text": 'Voice needs: pip install "opensky[voice]"'})
            return
        self.recording = True
        self.emit({"type": "recording", "on": True})
        try:
            self.recorder.start(on_level=lambda level: self.emit({"type": "level", "value": round(level, 3)}),
                                on_done=self._sentence_done, continuous=True, on_pause=self._paused)
        except Exception as e:  # no microphone, or it is in use: check_microphone tries again
            self.recording = False
            self.emit({"type": "recording", "on": False})
            if str(e) != self.mic_error:
                self.emit({"type": "error", "text": f"Could not open the microphone: {e}"})
            self.mic_error = str(e)
            return
        self.mic_error = None

    def check_microphone(self, now: float) -> None:
        """Keep always-on listening alive: reopen the microphone after it was unplugged, the PC slept, or it failed to open."""
        if self.muted or self.recorder is None or self.transcribe is None:
            return
        if self.recording:
            if now - self.recorder.heard_at < MIC_STALL_SECONDS:
                return
            log.warning("no sound from the microphone for %.0f s; opening it again", now - self.recorder.heard_at)
            self._end_listening()
        self.recorder.refresh()  # find microphones plugged in since
        self.listen()

    def voice_stop(self, msg: dict) -> None:
        """Stop listening; transcribe and run the last words, unless the user cancelled."""
        self.muted = True
        if not self.recording:
            return
        self.recording = False
        wav = self.recorder.stop()
        self.emit({"type": "recording", "on": False})
        if msg.get("cancel"):
            return
        self.wake()  # the last words before the mic button are meant for OpenSky
        threading.Thread(target=self._hear, args=(wav,), daemon=True).start()

    def _paused(self, wav: bytes, version: int) -> None:
        """The speaker paused: transcribe now, so the text is ready if that was the end of the sentence."""
        early: Future = Future()
        self.early = (version, early)
        try:
            early.set_result(self.transcribe(wav))
        except Exception as e:
            early.set_exception(e)

    def _sentence_done(self) -> None:
        """The speaker finished: act on that sentence while the microphone keeps listening for the next."""
        if not self.recording:
            return
        early, self.early = self.early, None
        current = early is not None and early[0] == self.recorder.version  # nothing said since that pause
        wav = self.recorder.take()
        threading.Thread(target=self._hear, args=(wav, True, early[1] if current else None), daemon=True).start()

    def _end_listening(self) -> None:
        if self.recording:
            self.recording = False
            self.recorder.stop()
            self.emit({"type": "recording", "on": False})

    def _hear(self, wav: bytes, listening: bool = False, early: Future | None = None) -> None:
        try:
            text = early.result() if early is not None else self.transcribe(wav)
        except Exception as e:
            log.exception("transcription failed")
            self.emit({"type": "error", "text": f"Could not transcribe: {e}"})
            return
        if not text:  # silence, or noise
            if not listening:
                self.emit({"type": "status", "text": "I didn't catch that"})
            return
        log.info("heard: %s", text)
        if QUIT.match(text):
            self.quit()
            return
        if self.asking:  # a review is open: yes or no answers it, anything else waits for the next turn
            answer = YES.match(text) or NO.match(text)
            if answer is None:
                self.run_task({"text": text})
                return
            rest = text[answer.end():].strip(" ,.!?")
            if NO.match(text) and rest:  # "no, write to Alex": deny, and say what to do instead
                self.run_task({"text": rest})
            self.confirm_answer({"ok": bool(YES.match(text))})
            return
        if not self.running and self.cfg.wake_word and time.monotonic() > self.awake_until:
            match = WAKE.match(text)
            if match is None:  # not said to OpenSky
                return
            text = match.group(1).strip()
            if not text:  # "Sky." alone: show the bar; the next sentence is the task
                self.wake()
                self.emit({"type": "summon", "label": ""})
                return
        self.awake_until = 0.0
        self.emit({"type": "transcript", "text": text})
        self.run_task({"text": text})  # a new task, or a change to the running one

    def quit(self) -> None:
        """The user said to close OpenSky: stop work, close the microphone, and tell the app to quit."""
        self.stop({"why": "Closing"})
        self.muted = True
        self._end_listening()
        self.emit({"type": "quit"})

    def new_chat(self, _msg: dict) -> None:
        if not self.running and self.agent is not None:
            self.agent.reset()

    # -- called by the agent thread --------------------------------------------

    def ask(self, description: str) -> bool:
        """Blocks the agent until the user presses Allow or Deny."""
        self._confirm.clear()
        self._confirm_ok = False
        self.asking = True
        self.emit({"type": "confirm", "text": description})
        try:
            self._confirm.wait(CONFIRM_TIMEOUT)
        finally:
            self.asking = False
        return self._confirm_ok and not (self.agent and self.agent.stop_event.is_set())


COMMANDS: dict[str, Callable[[Engine, dict], Any]] = {
    "hello": Engine.hello,
    "settings.get": Engine.get_settings,
    "settings.save": Engine.save_settings,
    "models.list": Engine.list_models,
    "task.run": Engine.run_task,
    "task.stop": Engine.stop,
    "task.confirm": Engine.confirm_answer,
    "chat.new": Engine.new_chat,
    "voice.start": Engine.voice_start,
    "voice.stop": Engine.voice_stop,
}


def _wire_voice(engine: Engine) -> None:
    """Microphone plus the fastest transcriber available: Whisper on this PC, else the provider's API."""
    from opensky import voice

    if not voice.available():
        return
    if voice.local_available():
        whisper = voice.LocalWhisper()
        engine.transcribe = whisper.transcribe
        threading.Thread(target=_quietly, args=(whisper.warm,), daemon=True).start()
    else:
        from opensky.llm import make_stt_client

        def cloud(wav: bytes) -> str:
            return voice.transcribe(make_stt_client(engine.cfg), engine.cfg.stt_model, wav)

        engine.transcribe = cloud
    engine.recorder = voice.Recorder()


def _quietly(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception:  # the first task reports it properly
        log.warning("warm-up failed", exc_info=True)


class JsonOverlay:
    """The overlay as the agent sees it; every call becomes an event for the shell to draw."""

    def __init__(self, emit: Emit) -> None:
        self.emit = emit

    def _send(self, op: str, **args) -> None:
        self.emit({"type": "overlay", "op": op, "args": args})

    def point(self, x, y, label):
        self._send("point", x=x, y=y, label=label)

    def annotate(self, shape, geom, text, color):
        self._send("annotate", shape=shape, geom=geom, text=text, color=color)

    def say(self, text):
        self._send("say", text=text)

    def clear(self):
        self._send("clear")

    def pulse(self, x, y):
        self._send("pulse", x=x, y=y)

    def style(self, background, color):
        self._send("style", background=background, color=color)


def _stdout_emitter() -> Emit:
    lock = threading.Lock()
    out = sys.stdout

    def emit(event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False)
        with lock:
            out.write(line + "\n")
            out.flush()

    return emit


def serve() -> int:
    """Run the engine on stdin/stdout until the shell closes stdin."""
    from opensky import context as ctx
    from opensky.actions import Executor
    from opensky.agent import Agent
    from opensky.llm import make_client
    from opensky.logs import setup_logging
    from opensky.monitor import InputMonitor
    from opensky.screen import capture, enable_dpi_awareness
    from opensky.tools import ToolBox

    setup_logging()
    enable_dpi_awareness()  # capture, input and overlay all agree on physical pixels
    sys.stdout.reconfigure(encoding="utf-8")
    emit = _stdout_emitter()
    cfg = load_config()
    executor = Executor(cfg.mouse_speed)
    toolbox = ToolBox(executor, capture=lambda: capture(cfg.screenshot_max_width, cfg.grid), overlay=JsonOverlay(emit))

    def make_agent(engine: Engine) -> Agent:
        _, model, _ = engine.cfg.resolve()
        executor.mouse_speed = engine.cfg.mouse_speed
        previous = engine.agent

        def confirm(description: str) -> bool:
            with monitor.paused():
                handle = ctx.foreground_handle()
                ok = engine.ask(description)
                ctx.focus_handle(handle)  # after a Deny too: the agent's next keys must not land in the bar
            return ok

        agent = Agent(make_client(engine.cfg), model, toolbox, max_steps=engine.cfg.max_steps,
                      keep_screenshots=engine.cfg.keep_screenshots, settle_seconds=engine.cfg.settle_seconds,
                      confirm=confirm, confirm_all=engine.cfg.confirm_all_actions, on_event=engine.on_agent_event,
                      instructions=engine.cfg.instructions)
        if previous is not None:  # same conversation, current system prompt
            agent.messages = [agent.messages[0], *previous.messages[1:]]
        return agent

    engine = Engine(cfg, emit, make_agent)

    def quick(text: str) -> str | None:
        """Open an app, or run an everyday command, at once and without the model."""
        from opensky import commands
        from opensky.apps import quick_open

        hit = quick_open(text)
        if hit is not None:
            name, program = hit
            emit({"type": "tool", "text": f"open({name})"})
            try:
                executor.open(program)
            except Exception as e:
                return f"Could not open {name}: {e}"
            return f"Opened {name}."
        command = None if engine.cfg.confirm_all_actions else commands.parse(text)
        if command is None:
            return None
        emit({"type": "tool", "text": command.done})
        try:
            commands.run(command, executor)
        except Exception as e:
            return f"Could not do that: {e}"
        return command.done

    engine.quick = quick
    _wire_voice(engine)

    def on_hotkey() -> None:
        if engine.running:
            engine.stop({"why": "Stopped"})
            return
        context = {"window": ctx.active_window_title(), "handle": ctx.foreground_handle()}
        if engine.cfg.grab_selection:
            context["selection"] = ctx.grab_selection()
        engine.context = context
        label = [f"In: {context['window'][:60]}"] if context.get("window") else []
        if context.get("selection"):
            label.append(f"Selection: {len(context['selection'])} chars")
        emit({"type": "summon", "label": "  ".join(label)})
        engine.voice_start({})  # the shortcut wakes OpenSky: the next sentence needs no "Sky"

    def on_takeover(seconds: float) -> None:
        if engine.running and engine.agent is not None:
            engine.agent.hold(seconds)

    monitor = InputMonitor(cfg.hotkey, executor, on_hotkey=on_hotkey, on_stop=lambda why: engine.stop({"why": why}),
                           on_takeover=on_takeover, mouse_interrupt=cfg.mouse_interrupt)

    # Focus goes back to the user's app before the agent acts; Esc and mouse watch it.
    original_work = engine._work

    def work(text: str, context: dict) -> None:
        ctx.focus_handle(engine.context.get("handle"))
        monitor.arm()
        try:
            original_work(text, context)
        finally:
            monitor.disarm()

    engine._work = work  # type: ignore[method-assign]

    def on_saved(saved: Config) -> None:
        if saved.hotkey != monitor.hotkey:
            monitor.stop()
            monitor.hotkey = saved.hotkey
            monitor.start()

    engine.on_saved = on_saved
    monitor.start()
    emit({"type": "ready", **engine.hello({})})
    engine.listen()  # always on: OpenSky is driven by voice

    def watch_microphone() -> None:
        while True:
            time.sleep(2)
            engine.check_microphone(time.monotonic())

    threading.Thread(target=watch_microphone, daemon=True).start()
    engine.prewarm()
    for line in sys.stdin:
        if line.strip():
            engine.handle_line(line)
    monitor.stop()
    return 0
