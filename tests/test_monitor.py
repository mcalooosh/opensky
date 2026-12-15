from types import SimpleNamespace

from opensky.monitor import RESUME_AFTER, InputMonitor


class Cursor:
    last_pos = None

    def __init__(self, busy=False):
        self.busy = busy

    def cursor(self):
        return (0, 0)

    def agent_is_busy(self):
        return self.busy


def watching(busy=False):
    events = []
    monitor = InputMonitor("<ctrl>+<alt>+<space>", Cursor(busy), on_hotkey=lambda: None,
                           on_stop=lambda why: events.append(("stop", why)),
                           on_takeover=lambda seconds: events.append(("hold", seconds)))
    monitor.arm()
    return monitor, events


ESC = SimpleNamespace(name="esc")
LETTER = SimpleNamespace(char="a")


def test_moving_the_mouse_pauses_instead_of_stopping():
    monitor, events = watching()
    monitor._on_move(100, 100, False)
    assert events == [("hold", RESUME_AFTER)]
    monitor._on_move(110, 100, False)  # small jitter after taking over is not a new takeover
    assert len(events) == 1
    monitor._on_move(300, 100, False)
    assert len(events) == 2  # still moving keeps it paused


def test_opensky_s_own_input_is_not_the_user():
    monitor, events = watching()
    monitor._on_move(500, 500, True)
    monitor._on_press(LETTER, True)
    assert events == []
    busy, busy_events = watching(busy=True)
    busy._on_move(500, 500, False)
    assert busy_events == []


def test_typing_pauses_and_esc_twice_stops():
    monitor, events = watching()
    monitor._on_press(LETTER, False)
    assert events == [("hold", RESUME_AFTER)]
    monitor._on_press(ESC, False)
    monitor._on_press(ESC, False)
    assert events[-1][0] == "stop"


def test_nothing_happens_when_no_task_runs():
    monitor, events = watching()
    monitor.disarm()
    monitor._on_move(500, 500, False)
    monitor._on_press(LETTER, False)
    assert events == []


def test_a_review_is_not_a_takeover_and_esc_twice_stops_the_task_after_it():
    monitor, events = watching()
    with monitor.paused():  # the user moves to Deny and clicks it
        monitor._on_move(500, 500, False)
        monitor._on_click(500, 500, None, True, False)
    assert events == []
    monitor._on_press(ESC, False)
    monitor._on_press(ESC, False)
    assert [kind for kind, _ in events] == ["stop"]
