"""Robot test 10 Dec (logs/session_20261210_*.jsonl) and 8 Dec 12:55: what went wrong, now as tests.

1. The camera had moved ~10 px since setup-scene: an EMPTY holder read as "three white pills and a
   yellow pill", the bins and the holder's edge showed yellow pills that were shadows.
2. Conversation: "So do that." / "Complete the task." after a proposal proposed again; a question in
   between closed the proposal; after "Wait." new tasks never started; "Bye." did not end.
Synthetic pictures, simulated arm, fake LLM. No robot, camera, GPU or Ollama.
"""
import cv2
import numpy as np

from robot.body.sim import SimArm, SimEyes
from robot.brain.agent import Agent
from robot.config import load_config
from robot.senses.ears import ListeningEars, Utterance
from robot.senses.perception import Eyes, SceneMap, classify_pixels, dominant
from tests.test_agent import HOLES, Lines
from tests.test_reasoner import FakeMind, goal, move

HOLE_XY = {"top left": [485, 236], "top right": [438, 237], "bottom left": [477, 189], "bottom right": [433, 187]}
BINS = {1: [118, 228, 183, 292], 2: [137, 161, 188, 216]}


def table_picture(pills=None):
    """A cream table with rails, two black bins and a white holder with four dents (+ pills)."""
    rng = np.random.default_rng(1)
    img = np.full((480, 640, 3), (180, 196, 205), np.uint8)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    for x in (120, 470):                                               # rails: texture for the alignment
        cv2.line(img, (x, 60), (x + 20, 470), (150, 150, 150), 6)
    cv2.line(img, (110, 100), (520, 95), (150, 150, 150), 6)
    cv2.rectangle(img, (280, 0), (360, 180), (30, 30, 30), -1)        # the arm at rest
    for (x1, y1, x2, y2) in BINS.values():
        cv2.rectangle(img, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), (25, 25, 25), -1)
    cv2.rectangle(img, (410, 160), (510, 262), (238, 240, 240), -1)   # the holder
    for x, y in HOLE_XY.values():
        cv2.circle(img, (x, y), 10, (165, 170, 172), -1)               # an empty dent (shadowed)
    for hole, bgr in (pills or {}).items():
        x, y = HOLE_XY[hole]
        cv2.circle(img, (x, y), 9, bgr, -1)
    return img


def shifted(img, dx, dy, deg=0.0):
    m = cv2.getRotationMatrix2D((320, 240), deg, 1.0)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(img, m, (640, 480), borderMode=cv2.BORDER_REPLICATE)


def eyes_for(ref):
    cfg = load_config()
    return Eyes(cfg, scene_map=SceneMap.from_points(cfg, HOLE_XY, BINS), reference=ref)


# ============================================================ the camera moved ===
def test_a_moved_camera_misreads_the_holes_until_the_eyes_align():
    ref = table_picture()
    eyes = eyes_for(ref)
    now = shifted(ref, 3, 9, 0.5)                                     # like 10 Dec: ~10 px at the holder
    before = [h.occupied for h in eyes.measure(now)[0]]
    assert any(before)                                                # the empty holder looked occupied
    info = eyes.align(now)
    assert info["ok"] and info["changed"] and 6 <= info["shift_px"] <= 14
    assert [h.occupied for h in eyes.measure(now)[0]] == [False] * 4
    assert eyes.align(now)["changed"] is False                        # nothing moved since
    assert eyes.map_version == 1


def test_after_aligning_a_real_pill_is_still_found():
    ref = table_picture()
    eyes = eyes_for(ref)
    eyes.align(shifted(ref, 3, 9, 0.5))
    with_pill = shifted(table_picture({"top right": (30, 30, 200)}), 3, 9, 0.5)
    holes = {h.name: h for h in eyes.measure(with_pill)[0]}
    assert holes["top right"].occupied and holes["top right"].color == "red"
    assert not holes["top left"].occupied and not holes["bottom left"].occupied


def test_a_view_that_moved_too_far_is_not_guessed():
    ref = table_picture()
    eyes = eyes_for(ref)
    info = eyes.align(shifted(ref, 60, 50, 0.0))
    assert not info["ok"] and "setup-scene" in info["why"]
    assert eyes.map.holes == HOLE_XY                                   # the map was left alone


def test_dark_shadows_are_not_yellow_pills():
    shadow = np.full((50, 3), (52, 86, 92), np.uint8)                 # the rail's shadow, 10 Dec
    pill = np.full((50, 3), (59, 179, 210), np.uint8)                 # a real yellow pill
    assert dominant(classify_pixels(shadow))[0] == "brown"
    assert dominant(classify_pixels(pill))[0] == "yellow"


# =============================================================== conversation ===
def make(layout, plans, goals=()):
    cfg = load_config()
    cfg["agent"]["understanding"] = "reasoner"
    eyes = SimEyes(dict(zip(HOLES, layout)))
    arm = SimArm(eyes)
    voice = Lines(arm)
    mind = FakeMind(plans, goals)
    return Agent(cfg, eyes, arm, voice, mind, sync=True), arm, voice, mind


def test_so_do_that_runs_the_proposal():
    agent, arm, voice, mind = make(["", "red", "", "yellow"], [move(("P1", 1), action="propose")], [goal(open_=True)])
    agent.handle("can you pick all the red pills and put them in bin 1")
    assert voice.lines[-1].startswith("Shall I put") and not arm.moves
    agent.handle("So do that.")
    assert arm.moves == [("red", "top right", 1)] and len(mind.users) == 1     # no second LLM round


def test_a_question_in_between_keeps_the_proposal_open():
    agent, arm, voice, mind = make(["", "red", "", "yellow"],
                                   [move(("P1", 1), action="propose"),
                                    {"think": "", "action": "answer", "moves": [], "mode": "add", "why": "",
                                     "say": "You asked me to put the red pill in bin 1. Shall I do that now?"}],
                                   [goal(open_=True)])
    agent.handle("put the red pill away")
    agent.handle("What was the task?")
    assert not arm.moves and agent.pending is not None
    agent.handle("Yeah, please.")
    assert arm.moves == [("red", "top right", 1)]


def test_a_new_task_after_wait_starts():
    agent, arm, voice, mind = make(["", "red", "", ""], [move(("P1", 1))], [goal((1, "red", 1))])
    agent.quick("pause", "wait")
    assert agent.hands.paused
    agent.handle("put the red pill in bin 1")
    assert arm.moves == [("red", "top right", 1)] and not agent.hands.paused


def test_bye_ends_the_session():
    agent, arm, voice, mind = make(["red", "", "", ""], [])
    assert agent.handle("Bye.") is False and voice.lines[-1].startswith("Goodbye") and not mind.users


def test_the_push_to_talk_hint_only_for_sentences_to_the_robot():
    cfg = load_config()
    cfg["listen"] = {"push_to_talk": True}
    hints = []
    ears = ListeningEars(cfg, None, lambda h: None)
    ears.on_not_pressed = hints.append
    texts = iter(["Did I tell you about Google?", "I cleared the online assessment.", "Can you hear me?"])
    ears.transcriber = type("T", (), {"transcribe": staticmethod(lambda audio: (next(texts), 0.1))})()
    for _ in range(3):
        ears._work.put(Utterance(audio=np.zeros(8000, np.float32), t_start=0.0, t_end=1.0, gated=True))
    ears._work.put(None)
    ears._stt_loop()
    assert hints == ["Can you hear me?"]


def test_a_bin_chosen_by_a_rule_moves_but_no_bin_at_all_is_proposed():
    """8 Dec: "put it in the bin where the pill count is less" was proposed again and again;
    10 Dec eval: "put the blue one away" must still be proposed (both readings had invented bin 1)."""
    from robot.brain.reasoner import Reasoner
    from tests.test_reasoner import world
    w = world(["yellow", "", "", ""], elsewhere=[("red", "bin 1", "in bin 1"), ("blue", "bin 1", "in bin 1"),
                                                ("green", "bin 2", "in bin 2")])
    rule = {**goal((2, "yellow", 1)), "bins_from_words": True}
    d = Reasoner(FakeMind([move(("P1", 2))], [rule]), 2).decide(
        "put the remaining pill in the bin where the pill count is less", w)
    assert d.action == "move"
    none = {**goal((1, "yellow", 1)), "bins_from_words": False}
    d = Reasoner(FakeMind([move(("P1", 1))], [none]), 2).decide("put the yellow one away", w)
    assert d.action == "propose"
