"""8 Dec: the plan on the picture, a hand in the arm's way, pointing, push-to-talk.

Synthetic pictures, simulated arm, fake LLM, fake microphone. No robot, camera, GPU or Ollama.
(The hand detector was also checked on the 48 recorded episodes: 0 false hands in 4047 pictures -
`python main.py hand-check --episodes`.)
"""
import threading
import time

import cv2
import numpy as np

from robot.body.hand_guard import HandGuard
from robot.body.sim import SimArm, SimEyes
from robot.brain.agent import Agent
from robot.config import load_config
from robot.senses.ears import ListeningEars, Utterance
from robot.senses.hands_watch import HandSeen, HandWatch
from robot.senses.live import draw_plan
from tests.test_agent import HOLES, FakeWhisper, Lines, feed, wait_for
from tests.test_reasoner import FakeMind, goal, move

CREAM = (190, 205, 215)        # the table (BGR)
SKIN = (150, 175, 225)         # a light skin tone
SKIN_DARK = (62, 88, 140)      # a dark skin tone


class Map:
    holes = {"top left": (485, 236), "top right": (438, 237), "bottom left": (477, 189), "bottom right": (433, 187)}
    bins = {1: (80, 150, 140, 210), 2: (80, 80, 140, 140)}

    def spacing(self):
        return 44.0

    def radius(self):
        return 11

    def centre(self):
        return (459, 212)


class FakeEyes:
    def __init__(self):
        self.map = Map()
        self.ref = np.full((480, 640, 3), CREAM, np.uint8)
        cv2.rectangle(self.ref, (410, 165), (510, 260), (238, 240, 240), -1)       # the white holder

    def reference(self):
        return self.ref


def hand_picture(ref, tone, tip, base):
    out = ref.copy()
    tip, base = np.array(tip, float), np.array(base, float)
    d = (tip - base) / np.linalg.norm(tip - base)
    palm = tip - d * 70
    cv2.line(out, tuple(base.astype(int)), tuple(palm.astype(int)), tone, 46)
    cv2.ellipse(out, tuple(palm.astype(int)), (34, 28), float(np.degrees(np.arctan2(d[1], d[0]))), 0, 360, tone, -1)
    cv2.line(out, tuple((palm + d * 20).astype(int)), tuple(tip.astype(int)), tone, 12)
    return out


# ============================================================ the hand ===
def test_a_hand_is_found_for_light_and_dark_skin_and_where_it_points():
    eyes = FakeEyes()
    hw = HandWatch(load_config(), eyes)
    targets = [(k, x, y) for k, (x, y) in Map.holes.items()]
    for tone in (SKIN, SKIN_DARK):
        hx, hy = Map.holes["top right"]
        hand = hw.detect(hand_picture(eyes.ref, tone, (hx + 18, hy + 18), (640, 479)))
        assert hand is not None and hand.pointing
        assert hw.pointed(hand, targets) == "top right"
        assert hand.in_holder                                   # the finger is over the holder


def test_the_black_arm_red_cables_and_pills_are_not_a_hand():
    eyes = FakeEyes()
    hw = HandWatch(load_config(), eyes)
    img = eyes.ref.copy()
    cv2.rectangle(img, (300, 0), (380, 220), (25, 25, 25), -1)                  # the arm
    cv2.line(img, (310, 0), (360, 200), (30, 30, 200), 5)                       # a red cable
    for (x, y), c in zip(Map.holes.values(), [(40, 40, 200), (200, 80, 30), (40, 40, 200), (40, 160, 230)]):
        cv2.circle(img, (x, y), 10, c, -1)                                      # pills
    assert hw.detect(img) is None
    assert hw.detect(eyes.ref) is None


# ======================================================= hand in the way ===
class HoldArm:
    def __init__(self):
        self.calls = []

    def hold(self, on, reason=""):
        self.calls.append(on)


def test_the_guard_holds_the_arm_while_a_hand_is_in_the_way_and_goes_on_after():
    arm, said = HoldArm(), []
    g = HandGuard(load_config(), arm, say=said.append, busy=lambda: True)
    way = HandSeen(area=5000, box=(0, 0, 1, 1), tip=(0, 0), base=(0, 0), centre=(0, 0), in_holder=True)
    g.on_hand(way, 10.0)
    assert arm.calls == []                                     # not for a flicker
    g.on_hand(way, 10.4)
    assert arm.calls == [True] and said == ["I'll wait. Your hand is in my way."]
    g.on_hand(None, 10.8)
    assert arm.calls == [True]                                 # gone, but not long enough
    g.on_hand(None, 11.5)
    assert arm.calls == [True, False] and said[-1] == "Thanks. I go on."


def test_a_hand_beside_the_holder_does_not_hold_and_continue_overrides():
    arm, said = HoldArm(), []
    g = HandGuard(load_config(), arm, say=said.append, busy=lambda: True)
    beside = HandSeen(area=5000, box=(0, 0, 1, 1), tip=(0, 0), base=(0, 0), centre=(0, 0), in_holder=False)
    for t in (1.0, 2.0, 3.0):
        g.on_hand(beside, t)
    assert arm.calls == []
    way = HandSeen(area=5000, box=(0, 0, 1, 1), tip=(0, 0), base=(0, 0), centre=(0, 0), in_holder=True)
    g.on_hand(way, 5.0)
    g.on_hand(way, 5.5)
    assert g.holding and g.override() and arm.calls == [True, False]
    g.on_hand(way, time.monotonic())                           # ignored for a while after "continue"
    g.on_hand(way, time.monotonic() + 0.5)
    assert arm.calls == [True, False]


def test_the_simulated_arm_waits_while_held():
    cfg = load_config()
    cfg["agent"]["understanding"] = "legacy"
    eyes = SimEyes(dict(zip(HOLES, ["red", "", "", ""])))
    arm = SimArm(eyes, move_s=0.3)
    agent = Agent(cfg, eyes, arm, Lines(arm), None, sync=False)
    arm.hold(True, "hand in the way")
    agent.hands.add([{"hole": "top left", "bin": 1, "color": "red"}], "test")
    time.sleep(0.4)
    assert not agent.hands.history and arm.status().get("held")
    arm.hold(False)
    assert wait_for(lambda: agent.hands.history, 3) and agent.hands.history[-1]["outcome"] == "done"
    agent.close()


# =============================================================== pointing ===
class FakeLive:
    def __init__(self, hit):
        self.hit = hit

    def pointed_between(self, t0, t1):
        return self.hit


def test_what_was_pointed_at_goes_into_the_world_model():
    cfg = load_config()
    cfg["agent"]["understanding"] = "reasoner"
    eyes = SimEyes(dict(zip(HOLES, ["red", "red", "red", "blue"])))
    arm = SimArm(eyes)
    mind = FakeMind([move(("P2", 2), think="pointed at P2")], [goal((2, "red", 1))])
    agent = Agent(cfg, eyes, arm, Lines(arm), mind, sync=True)
    agent.live = FakeLive(("top right", 438, 237))
    agent.handle("put this one in bin 2")
    assert ("POINTING: while speaking, the person pointed with a finger at P2 (the red pill in the top right "
            'hole). "This one", "that one"') in mind.users[0]
    assert "pointed with a finger at P2" in mind.goal_users[0]           # the second reading knows it too
    assert arm.moves == [("red", "top right", 2)]
    agent.close()


# ======================================================= plan + why ===
def test_the_reason_is_said_with_the_plan_and_shown_for_a_proposal():
    cfg = load_config()
    cfg["agent"]["understanding"] = "reasoner"
    eyes = SimEyes(dict(zip(HOLES, ["red", "red", "red", "blue"])))
    arm = SimArm(eyes)
    voice = Lines(arm)
    odd = {**move(("P4", 2)), "why": "Blue is the only pill that isn't red."}
    tidy = {**move(("P1", 1), ("P2", 1), action="propose"), "why": "Sorted by colour."}
    mind = FakeMind([odd, tidy], [goal((2, "blue", 1)), goal(open_=True)])
    agent = Agent(cfg, eyes, arm, voice, mind, sync=True)
    agent.handle("put the odd one out in bin 2")
    assert voice.lines[0] == "Okay. Blue is the only pill that isn't red. I'll take the blue one from the bottom right, into bin 2."
    agent.handle("tidy up the rest")
    plan = agent.plan_overlay()
    assert plan["why"] == "Sorted by colour." and [p["hole"] for p in plan["proposal"]] == ["top left", "top right"]
    assert voice.lines[-1].startswith("Sorted by colour. Shall I put")
    agent.close()


def test_the_plan_overlay_follows_the_queue():
    cfg = load_config()
    cfg["agent"]["understanding"] = "legacy"
    eyes = SimEyes(dict(zip(HOLES, ["red", "blue", "", ""])))
    arm = SimArm(eyes, move_s=0.5)
    agent = Agent(cfg, eyes, arm, Lines(arm), None, sync=False)
    tid = agent.hands.add([{"hole": "top left", "bin": 1, "color": "red"},
                           {"hole": "top right", "bin": 2, "color": "blue"}], "test")
    agent.hands.tasks[tid]["why"] = "Red first."
    assert wait_for(lambda: agent.hands.snapshot()["active"] is not None, 2)
    plan = agent.plan_overlay()
    assert [(s["n"], s["hole"], s["active"]) for s in plan["steps"]] == [(1, "top left", True), (2, "top right", False)]
    assert plan["why"] == "Red first."
    img = np.zeros((480, 640, 3), np.uint8)
    draw_plan(img, Map(), {**plan, "proposal": [{"hole": "bottom left", "bin": 2}]})
    assert img.any()                                           # drawn without errors
    agent.close()


# ============================================================ push-to-talk ===
def ptt_ears(heard):
    cfg = load_config()
    cfg["listen"] = {"silence_s": 0.5, "start_factor": 3.0, "push_to_talk": True, "tap_window_s": 2.0}
    ears = ListeningEars(cfg, FakeWhisper(), heard.append)
    return ears


def test_push_to_talk_takes_only_what_is_said_while_pressed():
    heard, talking = [], {"on": False}
    ears = ptt_ears(heard)
    t = feed(ears, 0.004, 1.0, talking, 0.0)                  # quiet room
    t = feed(ears, 0.2, 1.0, talking, t)                      # speech, NOT pressed
    t = feed(ears, 0.004, 0.7, talking, t)
    assert ears._work.get(timeout=1).gated
    ears.press(t)
    t = feed(ears, 0.2, 1.0, talking, t)                      # speech while pressed
    ears.release(t + 1.0)                                     # (a hold, not a tap)
    t = feed(ears, 0.004, 0.7, talking, t)
    assert not ears._work.get(timeout=1).gated
    ears.tap(t)                                               # a tap: the next sentence counts
    t = feed(ears, 0.2, 0.8, talking, t)
    t = feed(ears, 0.004, 0.7, talking, t)
    assert not ears._work.get(timeout=1).gated
    t = feed(ears, 0.2, 0.8, talking, t)                      # ... but only one
    t = feed(ears, 0.004, 0.7, talking, t)
    assert ears._work.get(timeout=1).gated


def test_stop_is_heard_without_pressing_and_nothing_else_is():
    heard = []
    ears = ptt_ears(heard)
    texts = iter(["stop", "put the red pill in bin 2"])
    ears.transcriber.transcribe = lambda audio: (next(texts), 0.1)
    for _ in range(2):
        ears._work.put(Utterance(audio=np.zeros(8000, np.float32), t_start=0.0, t_end=1.0, gated=True))
    ears._work.put(Utterance(audio=np.zeros(8000, np.float32), t_start=0.0, t_end=6.0, gated=True))  # too long
    ears._work.put(None)
    ears._stt_loop()
    assert [h.text for h in heard] == ["stop"]


def test_pressing_talk_makes_the_robot_stop_talking():
    stopped = []
    cfg = load_config()
    cfg["listen"] = {"push_to_talk": True}
    ears = ListeningEars(cfg, None, lambda h: None, is_talking=lambda: True, on_barge_in=lambda: stopped.append(1))
    ears.press()
    ears.press()                                              # key repeat: once
    assert stopped == [1] and ears.is_open()
    ears.release()


def test_a_sentence_without_pressing_gets_a_hint_once():
    """8 Dec robot test: "Can you hear me?" (not pressed) got no answer at all."""
    hints = []
    ears = ptt_ears([])
    ears.on_not_pressed = hints.append
    ears.transcriber.transcribe = lambda audio: ("Can you hear me?", 0.1)
    for _ in range(2):
        ears._work.put(Utterance(audio=np.zeros(8000, np.float32), t_start=0.0, t_end=1.0, gated=True))
    ears._work.put(None)
    ears._stt_loop()
    assert hints == ["Can you hear me?"]                       # once, not for every sentence


def test_the_greeting_is_one_short_hello_for_the_time_of_day():
    """17 Dec: just a greeting that fits the time and a friendly question - no table report, no offer
    to sort (the offer drew hole-to-bin arrows before any task), no instructions (they are in the app)."""
    import time as _t
    from robot.brain.agent import time_greeting
    cfg = load_config()
    eyes = SimEyes(dict(zip(HOLES, ["red", "blue", "blue", "red"])))
    arm = SimArm(eyes)
    voice = Lines(arm)
    agent = Agent(cfg, eyes, arm, voice, None, sync=True)
    agent.talk_hint = "To talk: hold the space bar."
    agent.greet(_t.strptime("2026-12-17 09:30", "%Y-%m-%d %H:%M"))
    said = voice.lines[-1]
    assert said.startswith("Good morning!") and said.endswith("?") and len(said.split()) <= 10
    assert "pill" not in said and "bin" not in said and "space bar" not in said
    assert agent.pending is None and agent.question == "" and agent.plan_overlay()["proposal"] == []
    assert agent.startup_notes == ["To talk: hold the space bar."]       # shown in the app instead
    for hhmm, start in (("14:00", "Good afternoon!"), ("19:00", "Good evening!"), ("23:30", "Hi!"),
                        ("02:00", "Hi!"), ("05:00", "Good morning!")):
        t = _t.strptime("2026-12-17 " + hhmm, "%Y-%m-%d %H:%M")
        g = time_greeting(t)
        assert g.startswith(start) or (start == "Hi!" and g.startswith("Hello!")), (hhmm, g)
    agent.close()
