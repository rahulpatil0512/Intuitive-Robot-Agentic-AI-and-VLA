"""Phase 3: live detection, scene events, announcer, live window, one voice at a time.

All with the simulated table (a drawn camera picture), so the REAL OpenCV code runs.
No camera, no arm, no GPU needed.
"""
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from robot.config import load_config
from robot.senses.live import Announcer, LivePerception, LiveView, SimTable, describe_change
from robot.senses.perception import Eyes

HOLES = ["top left", "top right", "bottom left", "bottom right"]
ROOT = Path(__file__).resolve().parents[1]


def setup(layout, **live):
    cfg = load_config()
    cfg["live"] = {"stable_frames": 4, "after_move_quiet_s": 1.0, "announce_delay_s": 0.5,
                   "window": False, **live}
    table = SimTable(HOLES, layout)
    eyes = Eyes(cfg, scene_map=table.scene_map(cfg), reference=table.reference())
    return cfg, table, eyes


class Clock:
    """Feeds pictures to LivePerception.step at 10 Hz of pretend time."""

    def __init__(self, live, table, ann=None):
        self.live, self.table, self.ann, self.t = live, table, ann, 0.0
        self.events = []

    def run(self, n, picture=None):
        for _ in range(n):
            self.t += 0.1
            self.events += self.live.step(self.table.render() if picture is None else picture, self.t)
            if self.ann is not None:
                self.ann.tick(self.t)
        return self


class Mouth:
    def __init__(self):
        self.lines = []

    def say(self, text):
        self.lines.append(text)


def summary(live):
    return live.scene(timeout=0).summary()


# ============================================================ detection ===
def test_live_sees_the_table_and_is_fast():
    cfg, table, eyes = setup({"top left": "red", "bottom right": "blue"})
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(4)
    assert live.ready() and not c.events                  # the first calm look is no "event"
    assert summary(live) == {"top left": "red", "top right": "empty",
                             "bottom left": "empty", "bottom right": "blue"}
    img = table.render()
    t0 = time.perf_counter()
    for _ in range(20):
        eyes.measure(img)
    assert (time.perf_counter() - t0) / 20 < 0.05          # measured ~1 ms; 10 checks/s are cheap


def test_one_odd_frame_changes_nothing():
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(4)
    table.take("top left")
    c.run(2)                                              # 2 of 4 frames: not stable yet
    table.put("red", "top left")
    c.run(6)
    assert not c.events and summary(live)["top left"] == "red"


def test_scene_events_added_removed_colour_empty():
    cfg, table, eyes = setup({"top left": "red", "bottom right": "blue"})
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(4)
    table.put("green", "top right")
    c.run(4)
    assert [(e.kind, e.hole, e.color) for e in c.events] == [("added", "top right", "green")]
    table.put("yellow", "top right")
    c.run(4)
    assert (c.events[-1].kind, c.events[-1].color, c.events[-1].old) == ("color_changed", "yellow", "green")
    for h in HOLES:
        table.take(h)
    c.run(4)
    kinds = [e.kind for e in c.events[2:]]
    assert kinds.count("removed") == 3 and kinds[-1] == "holder_empty"
    assert summary(live) == {h: "empty" for h in HOLES}
    assert not any(e.by_robot for e in c.events)


def test_paused_while_arm_busy_then_changes_count_as_robot():
    cfg, table, eyes = setup({"top left": "red", "top right": "blue"})
    busy = {"on": False}
    live = LivePerception(eyes, table, cfg, busy=lambda: busy["on"])
    c = Clock(live, table).run(4)
    busy["on"] = True
    table.take("top left")                                # the robot takes the pill ...
    c.run(10)
    assert live.paused == "arm busy" and summary(live)["top left"] == "red"   # ignored while moving
    busy["on"] = False
    c.run(4)
    ev = c.events[-1]
    assert (ev.kind, ev.hole, ev.by_robot) == ("removed", "top left", True)
    c.run(20)                                             # quiet time over: a user change is the user's
    table.put("green", "bottom left")
    c.run(4)
    assert (c.events[-1].kind, c.events[-1].by_robot) == ("added", False)


def test_paused_while_something_covers_the_holder():
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(4)
    table.arm_over = True                                 # dark gripper over the holder
    c.run(10)
    assert live.paused == "holder covered" and not c.events
    table.arm_over = False
    c.run(4)
    assert live.paused == "" and not c.events and summary(live)["top left"] == "red"


def test_fresh_scene_waits_for_new_pictures():
    cfg, table, eyes = setup({"top left": "red"}, detect_hz=50, stable_frames=3)
    live = LivePerception(eyes, table, cfg).start()
    try:
        assert live.scene(timeout=3).summary()["top left"] == "red"
        table.take("top left")
        t = time.monotonic()
        sc = live.scene(fresh_after=t, timeout=3)
        assert sc.summary()["top left"] == "empty"        # no stale picture from before t
        assert live.status()["fps"] >= 0
    finally:
        live.stop()


# ============================================================ announcer ===
def test_describe_change_sentences():
    before = {"top left": "red", "top right": None, "bottom left": "blue", "bottom right": None}
    # white on the white holder is never sure: "a pill", and later "the pill ... is gone"
    assert describe_change(before, {**before, "top right": "green", "bottom right": "white"}) == \
        ("I can see a green pill in the top right hole and a pill (I am not sure about its colour) "
         "in the bottom right hole now.")
    assert describe_change({**before, "top right": "white"}, before) == \
        "The pill in the top right hole is gone."
    assert describe_change(before, {**before, "top left": None}) == \
        "The red pill in the top left hole is gone."
    assert describe_change(before, {h: None for h in before}) == "The pill holder is empty now."
    assert describe_change(before, {**before, "bottom left": "green"}) == \
        "The pill in the bottom left hole is green now."
    assert "not sure" in describe_change(before, {**before, "top right": "white"}, {"top right": True})
    assert describe_change(before, dict(before)) == ""


def test_announcer_waits_until_calm_and_says_it_once():
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    mouth = Mouth()
    ann = Announcer(cfg, live, mouth)
    c = Clock(live, table, ann).run(4)
    table.put("blue", "top right")
    c.run(4)
    table.put("green", "bottom left")                     # a second pill shortly after
    c.run(12)
    assert mouth.lines == ["I can see a blue pill in the top right hole and a green pill in the "
                           "bottom left hole now."]


def test_announcer_quiet_while_busy_and_for_robot_moves():
    cfg, table, eyes = setup({"top left": "red", "top right": "blue"})
    busy = {"on": False}
    live = LivePerception(eyes, table, cfg, busy=lambda: busy["on"])
    mouth = Mouth()
    talking = {"on": True}
    ann = Announcer(cfg, live, mouth, can_speak=lambda: not talking["on"])
    c = Clock(live, table, ann).run(4)
    busy["on"] = True                                     # the robot moves the red pill
    table.take("top left")
    c.run(10)
    busy["on"] = False
    c.run(10)
    assert mouth.lines == []                              # its own move is not announced
    c.run(20)
    table.put("black", "bottom right")                    # now the user adds a pill ...
    c.run(10)
    assert mouth.lines == []                              # ... but someone is talking
    talking["on"] = False
    c.run(2)
    assert mouth.lines == ["I can see a black pill in the bottom right hole now."]


# ============================================================ live view ===
def test_live_view_draws_without_a_screen():
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    Clock(live, table).run(4)
    view = LiveView(cfg, table, eyes, live,
                    status=lambda: {"state": "moving", "step": 1, "of": 2, "phase": "GRASP",
                                    "target": "top left -> bin 1"},
                    chat=lambda: ("put the red pill in bin 1", "Okay."))
    img = table.render()
    out = view.render(img)
    assert out.shape[0] == img.shape[0] and out.shape[1] > img.shape[1]   # picture + side panel
    view.show_wrist = True
    assert view.render(img, wrist=img).shape == out.shape
    assert view.render(img, wrist=None).shape == out.shape


# ===================================================== agent with live ===
def test_agent_uses_live_scene_no_photo_and_checks_after_move():
    from robot.brain.agent import Agent
    from robot.body.sim import SimArm
    cfg, table, eyes = setup({"top left": "red", "top right": "blue"}, detect_hz=50, stable_frames=3,
                             after_move_quiet_s=0.5, announce_delay_s=0.1, announce=True)
    arm = SimArm(table, move_s=0.3)
    live = LivePerception(eyes, table, cfg, busy=arm.busy).start()
    eyes.live = live
    mouth = Mouth()
    agent = Agent(cfg, eyes, arm, mouth, None)
    ann = Announcer(cfg, live, mouth, can_speak=lambda: not agent.busy and not arm.busy()).start()
    try:
        agent.greet()
        assert mouth.lines[0].endswith("?") and "pill" not in mouth.lines[0]   # 17 Dec: a hello only
        assert agent.handle("put the red pill in bin 2")
        assert arm.moves == [("red", "top left", 2)]
        assert not any("take a look" in s.lower() for s in mouth.lines)
        assert "Done." in mouth.lines
        assert agent.last_heard == "put the red pill in bin 2"
        time.sleep(1.0)
        assert not any("gone" in s for s in mouth.lines)  # the robot's own move is not announced
        table.put("green", "bottom left")                 # the user adds a pill
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any("green" in s for s in mouth.lines):
            time.sleep(0.05)
        assert "I can see a green pill in the bottom left hole now." in mouth.lines
        assert agent.handle("what do you see")
        assert "green pill in the bottom left hole" in mouth.lines[-1]
    finally:
        ann.stop()
        live.stop()


# ============================================================== voice ===
def test_one_sentence_at_a_time_and_talking_flag():
    from robot.senses.speech import Silent
    v = Silent()
    order, flags = [], []

    def slow(text):
        order.append(("start", text))
        flags.append(v.speaking.is_set())
        time.sleep(0.05)
        order.append(("end", text))
    v._say = slow
    ts = [threading.Thread(target=v.say, args=(f"s{i}",)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert all(order[i][0] == "start" and order[i + 1] == ("end", order[i][1]) for i in range(0, 6, 2))
    assert all(flags) and not v.speaking.is_set()
    assert v.is_talking(tail_s=5.0) and not v.is_talking(tail_s=0.0)


# ================================================== real camera pictures ===
@pytest.mark.skipif(not (ROOT / "data" / "mock_frames.npz").is_file()
                    or not (ROOT / "data" / "scene_empty.png").is_file(),
                    reason="recorded pictures not on this PC (not in git)")
def test_live_on_recorded_camera_pictures():
    import cv2
    cfg = load_config()
    eyes = Eyes(cfg)
    frames = np.load(ROOT / "data" / "mock_frames.npz")["camera1"]
    live = LivePerception(eyes, None, cfg)
    for i in range(10):
        live.step(cv2.cvtColor(frames[i * 20], cv2.COLOR_RGB2BGR), i * 0.1)
    assert summary(live) == {"top left": "red", "top right": "blue", "bottom left": "blue",
                             "bottom right": "red"}
    assert live.paused == "" and live.cover < 30
    empty = cv2.imread(str(ROOT / "data" / "scene_empty.png"))
    live2 = LivePerception(eyes, None, cfg)
    for i in range(10):
        live2.step(empty, i * 0.1)
    assert summary(live2) == {h: "empty" for h in HOLES}


def test_bin_check_uses_several_pictures():
    """One dark picture over the bin (shadow, reflection) must not hide a pill that is there."""
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(5)
    table.take("top left")
    table.bins.setdefault(2, []).append("red")
    c.run(5)
    seen = live.scene(timeout=0).bins[2].get("red", 0)
    assert seen > 0
    odd = table.render().copy()
    x1, y1, x2, y2 = eyes.map.bins[2]
    odd[min(y1, y2):max(y1, y2), min(x1, x2):max(x1, x2)] = 0      # one black picture
    c.run(1, picture=odd)
    assert live.scene(timeout=0).bins[2].get("red", 0) == seen
