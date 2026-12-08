"""Phase 4: LLM planner + validator, always-on session (ears / brain / hands / eyes / mouth),
task queue, talking during a task, stop / pause / cancel, barge-in, not hearing itself.

Simulated arm, fake LLM, fake microphone. No robot, camera, GPU, Ollama or sound card.
"""
import threading
import time

import numpy as np
import pytest

from robot.brain.agent import Agent
from robot.body.sim import SimArm, SimEyes
from robot.config import load_config
from robot.senses.ears import VAD, Heard, ListeningEars, is_own_voice, quick_command, strip_wake_word, vad_config
from robot.senses.mouth import LOW, NORMAL, SAFETY, Mouth
from robot.brain.planner import (SayStream, View, canon_hole, check_plan, normalise_plan, system_prompt,
                           user_message)
from robot.brain.session import Session

HOLES = ["top left", "top right", "bottom left", "bottom right"]


# ================================================================ helpers ===
def plan(*steps, mode="add", say="Okay."):
    return {"action": "plan", "say": say, "mode": mode, "steps": [{"hole": h, "bin": b} for h, b in steps]}


def reply(action, say=""):
    return {"action": action, "say": say, "mode": "add", "steps": []}


class FakeLLM:
    """Answers in order. delay: seconds per answer (a slow LLM). The user messages are kept."""
    enabled = True

    def __init__(self, answers, delay=0.0):
        self.answers, self.delay, self.users = list(answers), delay, []

    def chat_json(self, system, user, images=None, history=None):
        self.users.append(user)
        if self.delay:
            time.sleep(self.delay)
        return self.answers.pop(0) if self.answers else None


class Lines:
    """A voice that remembers what was said, when, and whether the arm was moving then."""

    def __init__(self, arm=None):
        self.lines, self.arm = [], arm
        self.log = []

    def say(self, text):
        self.lines.append(text)
        self.log.append((time.monotonic(), text, bool(self.arm and self.arm.busy())))


def view(layout, **kw):
    table = {h: {"occupied": bool(c), "color": c or None, "uncertain": False} for h, c in layout.items()}
    for h in kw.pop("unsure", []):
        table[h]["uncertain"] = True
    return View(holes=HOLES, n_bins=2, table=table, **kw)


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ============================================================== planner ===
def test_normalise_plan_and_hole_names():
    p = normalise_plan({"action": "plan", "steps": [{"hole": "Top-Left hole", "bin": "bin 2"},
                                                    {"hole": "upper right", "bin": 1}]}, HOLES)
    assert [(s["hole"], s["bin"]) for s in p.steps] == [("top left", 2), ("top right", 1)]
    assert normalise_plan({"action": "dance"}, HOLES) is None and normalise_plan("x", HOLES) is None
    assert canon_hole("the middle", HOLES) is None
    assert normalise_plan({"action": "plan", "mode": "Replace", "steps": []}, HOLES).mode == "replace"


def test_validator_safety_rules():
    v = view({"top left": "red", "top right": "red", "bottom left": "blue", "bottom right": ""},
             active={"hole": "top right", "bin": 2, "color": "red"},
             waiting=[{"hole": "bottom left", "bin": 2, "color": "blue"}], last_bin=None)

    def problems(answer, text, recent=None):
        return check_plan(normalise_plan(answer, HOLES), v, text, recent)
    assert problems(plan(("top left", 1)), "put the red pill in bin 1") == []
    assert any("empty" in p for p in problems(plan(("bottom right", 1)), "put it in bin 1"))
    assert any("moved right now" in p for p in problems(plan(("top right", 1)), "red in bin 1"))
    assert any("already waiting" in p for p in problems(plan(("bottom left", 1)), "blue in bin 1"))
    assert problems(plan(("bottom left", 1), mode="replace"), "no, the blue one in bin 1") == []
    assert any("does not exist" in p for p in problems(plan(("top left", 3)), "red in bin 3"))
    assert any("twice" in p for p in problems(plan(("top left", 1), ("top left", 1)), "red in bin 1"))
    # a bin nobody said (the active/waiting steps use bin 2, so bin 2 is "said")
    assert any("did not say bin 1" in p for p in problems(plan(("top left", 1)), "put the red one away"))
    assert problems(plan(("top left", 2)), "and the red one too") == []
    assert problems(plan(("top left", 1)), "the red one in the other bin") == []       # LLM resolves "other"
    assert problems(plan(("top left", 1)), "the left one", recent=["put red in bin 1"]) == []
    # colours: asked red, planned blue -> refused; "except" respected; "everything else" is broad
    v.active, v.waiting = None, []
    assert any("is blue" in p for p in problems(plan(("bottom left", 1)), "put the red pill in bin 1"))
    assert any("does not want the blue" in p
               for p in problems(plan(("bottom left", 1)), "put everything except blue in bin 1"))
    assert problems(plan(("top left", 1), ("bottom left", 2)),
                    "the red one in bin 1 and everything else in bin 2") == []
    # lavender is not a colour word we know: no colour check, the LLM matches it
    assert problems(plan(("bottom left", 1)), "the lavender one in bin 1") == []
    assert check_plan(normalise_plan(reply("chat", "hi"), HOLES), v, "hello") == []
    # "which one": 2 free red pills, the person said "the red pill" (no position): ask
    assert any("did not say which one" in p for p in problems(plan(("top left", 1)), "put the red pill in bin 1"))
    assert problems(plan(("top left", 1)), "put the top left red pill in bin 1") == []
    # 2 Dec (robot test): "a / one red pill" with two red pills -> ask which; "any" lets the robot choose
    assert [p.kind for p in problems(plan(("top left", 1)), "put a red pill in bin 1")] == ["which"]
    assert [p.kind for p in problems(plan(("top left", 2)), "queue to put one red pill in bin 2")] == ["which"]
    assert problems(plan(("top left", 1)), "put any red pill in bin 1") == []
    assert problems(plan(("top left", 1)), "one red pill in bin 1, you choose which") == []
    assert problems(plan(("top left", 1), ("top right", 1)), "put the red pills in bin 1") == []
    assert problems(plan(("top left", 1)), "the left one", recent=["put the red pill in bin 1"]) == []
    # the robot asked which BIN: "the second one" answers it
    v.question = "Into which bin should I put the blue pill, 1 or 2?"
    assert problems(plan(("bottom left", 2)), "the second one", recent=["put the blue pill away"]) == []


def test_validator_skip_and_dropped_waiting_steps():
    """Mistakes a smaller model made in the evaluation: 'skip the blue one' kept the blue pill;
    'do the red one first' silently dropped a waiting step."""
    v = view({"top left": "red", "top right": "", "bottom left": "green", "bottom right": "blue"},
             active={"hole": "bottom left", "bin": 1, "color": "green"},
             waiting=[{"hole": "bottom right", "bin": 2, "color": "blue"},
                      {"hole": "top left", "bin": 2, "color": "red"}], last_bin=1)

    def problems(answer, text):
        return check_plan(normalise_plan(answer, HOLES), v, text)
    # skip / leave / don't move: that colour must not be in the plan
    for text in ("skip the blue one", "leave the blue pill", "don't move the blue one", "forget the blue one"):
        assert any("does not want the blue" in p
                   for p in problems(plan(("bottom right", 2), ("top left", 2), mode="replace"), text)), text
        assert problems(plan(("top left", 2), mode="replace"), text) == [], text
    # a reorder must keep every waiting step
    assert any("drops" in p and "bottom right" in p
               for p in problems(plan(("top left", 2), mode="replace"), "do the red one first"))
    assert problems(plan(("top left", 2), ("bottom right", 2), mode="replace"), "do the red one first") == []
    # asked to remove: dropping is fine
    assert problems(plan(mode="replace"), "cancel everything else") == []
    assert problems(plan(("top left", 2), mode="replace"), "only the red one") == []
    # "drop it in the bin" is not a skip word: a normal plan stays fine
    v.active, v.waiting = None, []
    assert problems(plan(("bottom right", 1)), "take the blue one and drop it in bin 1") == []
    # "the red ones in bin 1 and the rest in bin 2": a red pill may not go to bin 2
    v.table["top right"] = {"occupied": True, "color": "red", "uncertain": False}
    sort = "sort them: the red ones in bin 1 and the rest in bin 2"
    assert any("red pills go to bin 1" in p for p in problems(
        plan(("top left", 2), ("top right", 1), ("bottom left", 2), ("bottom right", 2)), sort))
    assert problems(plan(("top left", 1), ("top right", 1), ("bottom left", 2), ("bottom right", 2)), sort) == []
    # counts split one colour over two bins: 2 Dec, the robot asks which one goes where ...
    split = problems(plan(("top left", 1), ("top right", 2)), "pick all the red pills, put 1 in bin 1 and one in bin 2")
    assert [p.kind for p in split] == ["which_bin"]
    # ... unless the person lets it choose
    assert problems(plan(("top left", 1), ("top right", 2)), "the red ones, any one in bin 1, the other in bin 2") == []


def test_state_message_has_what_the_llm_needs():
    v = view({"top left": "red", "top right": "", "bottom left": "green", "bottom right": "white"},
             unsure=["bottom right"], active={"hole": "top left", "bin": 2, "color": "red"},
             waiting=[{"hole": "bottom left", "bin": 1, "color": "green"}], arm="moving", last_bin=2,
             bins={2: ["blue"]}, question="Into which bin?", history=[("person", "hi"), ("robot", "Hello.")])
    msg = user_message(v, "what are you doing?")
    for part in ("top left = red (moving now -> bin 2)", "bottom left = green (waiting -> bin 1)",
                 "bottom right = white (colour not sure)", "top right = empty", "bin 2 has 1 pill (blue)",
                 "LAST BIN: 2", "your open question: Into which bin?", "person: hi",
                 'The person says: "what are you doing?"'):
        assert part in msg, part
    sp = system_prompt(HOLES, 2)
    assert "NEVER choose a bin yourself" in sp and "top left, top right" in sp


def test_say_stream_speaks_sentences_while_written():
    said = []
    st = SayStream(said.append)
    text = '{"action": "chat", "say": "I am fine. The arm is \\"busy\\" now! What next?", "steps": []}'
    for i in range(0, len(text), 3):                      # arrives in small pieces
        st.feed(text[i:i + 3])
        if len(said) == 1:
            assert '"steps"' not in st.buf                # the first sentence came before the rest
    assert said == ["I am fine.", 'The arm is "busy" now!', "What next?"]
    plans = []
    st2 = SayStream(plans.append)
    for ch in '{"action": "plan", "say": "Okay. I go.", "steps": []}':
        st2.feed(ch)
    assert plans == []                                    # plans are announced by the code, not streamed


# ============================================================= brain ===
def make(layout, answers, move_s=0.0, rest_s=0.0, sync=True, delay=0.0, uncertain=None, **opts):
    cfg = load_config()
    # these tests speak the 7 Dec planner's reply format (hole -> bin); the reasoner (8 Dec) has
    # its own tests in tests/test_reasoner.py
    cfg["agent"]["understanding"] = opts.pop("understanding", "legacy")
    cfg["agent"].update(opts)
    eyes = SimEyes(dict(zip(HOLES, layout)), uncertain)
    arm = SimArm(eyes, move_s=move_s, rest_s=rest_s)
    voice = Lines(arm)
    llm = FakeLLM(answers, delay) if answers is not None else None
    agent = Agent(cfg, eyes, arm, voice, llm, sync=sync)
    return agent, arm, voice, eyes, llm


def test_counts_example_from_the_change_request():
    """3 red + 1 blue: 'pick all the red pills, put 2 in bin 1 and one in bin 2'.
    7 Dec (intuitive): the red pills are all the same to the person - the robot just does it."""
    agent, arm, voice, eyes, llm = make(["red", "red", "red", "blue"],
                                        [plan(("top left", 1), ("top right", 1), ("bottom left", 2))])
    agent.handle("pick all the red pills, put 2 in bin 1 and one in bin 2")
    assert arm.moves == [("red", "top left", 1), ("red", "top right", 1), ("red", "bottom left", 2)]
    assert voice.lines[0] == "Okay. Three pills: two red into bin 1 and the red one into bin 2."
    assert voice.lines[-1] == "All done." and eyes.layout["bottom right"] == "blue"


def test_counts_example_asks_when_choosing_is_off():
    """agent.choose_for_me: false = the 2 Dec behaviour: ask which one goes to bin 2."""
    agent, arm, voice, eyes, llm = make(["red", "red", "red", "blue"],
                                        [plan(("top left", 1), ("top right", 1), ("bottom left", 2)),
                                         plan(("top left", 1), ("top right", 1), ("bottom left", 2))],
                                        choose_for_me=False)
    agent.handle("pick all the red pills, put 2 in bin 1 and one in bin 2")
    assert not arm.moves
    assert voice.lines[-1] == "Which one should go to bin 2: top left, top right or bottom left?"
    agent.handle("the bottom left one")
    assert arm.moves == [("red", "top left", 1), ("red", "top right", 1), ("red", "bottom left", 2)]
    agent.close()


def test_impossible_request_and_chat():
    agent, arm, voice, _, llm = make(["red", "", "", ""],
                                     [reply("chat", "I do not see a yellow pill. I see a red pill."),
                                      reply("chat", "I only have two bins.")])
    agent.handle("put the yellow pill in bin 1")
    agent.handle("put it in bin 5")
    assert not arm.moves and voice.lines == ["I do not see a yellow pill. I see a red pill.",
                                             "I only have two bins."]
    agent.close()


def test_unsure_colour_needs_a_yes_in_llm_mode():
    agent, arm, voice, _, _ = make(["white", "", "", ""], [plan(("top left", 1))] * 2,
                                   uncertain=["top left"])
    agent.handle("put the white pill in bin 1")
    assert not arm.moves and "not fully sure" in voice.lines[-1]
    agent.handle("no")
    assert not arm.moves and agent.pending is None
    agent.handle("put the white pill in bin 1")
    agent.handle("yes")
    assert arm.moves == [("white", "top left", 1)]
    agent.close()


def test_llm_down_uses_the_rule_reader():
    agent, arm, voice, _, llm = make(["red", "", "", ""], [None, None])
    agent.handle("put the red pill in bin 2")
    assert arm.moves == [("red", "top left", 2)] and "Done." in voice.lines
    agent.close()


def test_ignore_people_talking_to_each_other():
    agent, arm, voice, _, _ = make(["red", "", "", ""], [reply("ignore")])
    agent.handle("Anna, put the red folder in the second drawer")
    assert not arm.moves and voice.lines == []
    agent.close()


# ============================================================ session ===
def session(layout, answers, move_s=0.4, rest_s=0.0, delay=0.0, **opts):
    agent, arm, voice, eyes, llm = make(layout, answers, move_s=move_s, rest_s=rest_s, sync=False,
                                        delay=delay, **opts)
    s = Session(load_config(), agent).start()
    return s, agent, arm, voice, eyes, llm


def test_talking_during_a_task_does_not_wait_for_the_arm():
    s, agent, arm, voice, _, llm = session(["red", "blue", "", ""],
                                           [plan(("top left", 2)),
                                            reply("chat", "I am moving the red pill to bin 2.")])
    s.submit("put the red pill in bin 2")
    assert wait_for(arm.busy)
    s.submit("what are you doing?")
    assert wait_for(lambda: "I am moving the red pill to bin 2." in voice.lines)
    when = next(b for _, t, b in voice.log if t == "I am moving the red pill to bin 2.")
    assert when, "the answer came while the arm was still moving"
    assert "top left = red (moving now -> bin 2)" in llm.users[1]
    assert agent.hands.wait_idle(5) and arm.moves == [("red", "top left", 2)]
    s.close()
    agent.close()


def test_new_task_during_a_task_is_queued():
    s, agent, arm, voice, _, _ = session(["red", "blue", "", ""],
                                         [plan(("top left", 2)), plan(("top right", 1))])
    s.submit("put the red pill in bin 2")
    assert wait_for(arm.busy)
    s.submit("and then the blue one to bin 1")
    assert wait_for(lambda: any(t.startswith("Okay. After this, I'll do the blue one") for t in voice.lines))
    assert wait_for(lambda: len(arm.moves) == 2, 6) and agent.hands.wait_idle(5)
    assert arm.moves == [("red", "top left", 2), ("blue", "top right", 1)]
    s.close()
    agent.close()


def test_changing_the_waiting_steps():
    s, agent, arm, voice, _, llm = session(["red", "blue", "green", ""],
                                           [plan(("top left", 2), ("top right", 2), ("bottom left", 2)),
                                            plan(("bottom left", 1), ("top right", 1), mode="replace")])
    s.submit("put all of them in bin 2")
    assert wait_for(arm.busy)
    s.submit("no, the green one first, and both in bin 1")
    assert wait_for(lambda: len(arm.moves) == 3, 8) and agent.hands.wait_idle(5)
    assert arm.moves == [("red", "top left", 2), ("green", "bottom left", 1), ("blue", "top right", 1)]
    assert "waiting -> bin 2" in llm.users[1]
    s.close()
    agent.close()


def test_cancel_the_rest():
    s, agent, arm, voice, _, _ = session(["red", "blue", "green", ""],
                                         [plan(("top left", 2), ("top right", 2), ("bottom left", 2)),
                                          reply("cancel", "Okay.")])
    s.submit("put all of them in bin 2")
    assert wait_for(arm.busy)
    s.submit("forget the rest")
    assert agent.hands.wait_idle(5)
    assert arm.moves == [("red", "top left", 2)]
    assert any("cancelled 2 waiting steps" in t for t in voice.lines)
    s.close()
    agent.close()


def test_stop_during_motion_is_immediate_even_with_a_slow_llm():
    s, agent, arm, voice, _, _ = session(["red", "blue", "", ""],
                                         [plan(("top left", 2)), plan(("top right", 1))],
                                         move_s=2.0, delay=0.0)
    s.submit("put the red one in bin 2")
    assert wait_for(arm.busy)
    agent.llm.delay = 1.5                                 # the LLM is slow now
    s.submit("then the blue one to bin 1")                # still thinking when the stop comes
    time.sleep(0.1)
    t0 = time.monotonic()
    assert s.submit("stop!") == "stop"
    assert time.monotonic() - t0 < 0.2 and arm.estops    # the arm got the stop at once
    assert "I stopped." in voice.lines
    assert agent.hands.wait_idle(5) and not agent.hands.pending
    assert s.wait_idle(5)
    assert arm.moves == [("red", "top left", 2)]          # nothing after the stop, not the queued plan
    assert any("I stopped, so I will not start that" in t for t in voice.lines)
    assert agent.arm.ready() and "go home" in agent.arm.ready()
    s.close()
    agent.close()


def test_go_home_after_a_stop():
    s, agent, arm, voice, _, _ = session(["red", "", "", ""], [plan(("top left", 2)), reply("home", "")],
                                         move_s=2.0)
    s.submit("red in bin 2")
    assert wait_for(arm.busy)
    s.submit("stop")
    assert agent.hands.wait_idle(5) and agent.hands.stopped
    s.submit("go home")
    # 7 Dec: after a stop it reminds the person that "continue" finishes the interrupted pick
    assert wait_for(lambda: any(l.startswith(("I am back in my rest pose.", "I'm back.")) for l in voice.lines))
    assert arm.homes == 1 and not agent.hands.stopped and agent.arm.ready() is None
    s.close()
    agent.close()


def test_pause_at_rest_then_continue():
    """The arm still waits at rest (like the real model's learned wait): 'wait' stops it at once,
    the pill waits at the front of the queue, 'continue' does it."""
    s, agent, arm, voice, eyes, _ = session(["red", "", "", ""], [plan(("top left", 2))], move_s=0.2, rest_s=1.0)
    s.submit("red in bin 2")
    assert wait_for(arm.busy)
    assert s.submit("wait") == "pause"
    assert wait_for(lambda: not arm.busy())
    assert agent.hands.pending and agent.hands.pending[0]["hole"] == "top left" and eyes.layout["top left"] == "red"
    assert s.submit("continue") == "resume"
    assert wait_for(lambda: eyes.layout["top left"] == "", 5)
    assert arm.moves == [("red", "top left", 2), ("red", "top left", 2)]   # started, paused, done
    s.close()
    agent.close()


def test_goodbye_ends_the_session():
    s, agent, _, voice, _, _ = session(["red", "", "", ""], [reply("goodbye", "Bye bye!")])
    s.submit("that's all for today")
    assert s.done.wait(3) and voice.lines[-1] == "Bye bye!"
    agent.close()


def test_wake_word_mode():
    cfg = load_config()
    cfg["listen"] = {"mode": "wake_word", "wake_words": ["robot"]}
    agent, arm, voice, _, llm = make(["red", "", "", ""], [plan(("top left", 2))], sync=False)
    s = Session(cfg, agent).start()
    assert s.submit("put the red pill in bin 2", "voice") == "ignored"       # not for the robot
    assert s.submit("Robot, put the red pill in bin 2", "voice") == "queued"
    assert s.wait_idle(3) and llm.users and 'The person says: "put the red pill in bin 2"' in llm.users[0]
    assert s.submit("stop", "voice") == "stop"                               # stop never needs it
    assert strip_wake_word("hey robot, wait", ["robot"]) == "wait"
    s.close()
    agent.close()


def test_quick_commands():
    for text, kind in (("Stop!", "stop"), ("stop the arm", "stop"), ("please stop now", "stop"),
                       ("wait", "pause"), ("hold on", "pause"), ("continue", "resume"), ("go on please", "resume"),
                       ("don't stop", "stop"), ("put it in bin 2 and stop", "stop"), ("Start. Stop.", "stop"),
                       ("Put the red pill in bin 2, no, halt!", "stop"), ("I stopped.", None),
                       ("put the red pill in bin 2", None), ("wait, put red in bin 1", None)):
        assert quick_command(text) == kind, text


# =============================================================== ears ===
def test_own_voice_is_not_taken_as_a_sentence():
    said = ["Okay. I see the red pill in the top left hole. I will put it in bin 2."]
    assert is_own_voice("I will put it in bin 2", said)
    assert is_own_voice("okay I see the red pill in the top left hole", said)
    assert not is_own_voice("put the blue pill in bin 1", said)
    ears = ListeningEars(load_config(), None, lambda h: None, robot_said=lambda: said)
    assert ears.judge(Heard("I will put it in bin 2.", 0)).dropped == "own voice"
    assert ears.judge(Heard("Thank you.", 0)).dropped.startswith("noise")
    assert ears.judge(Heard("stop", 0)).dropped == ""              # a stop is never dropped
    assert ears.judge(Heard("put the blue pill in bin 1", 0)).dropped == ""


class FakeWhisper:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio):
        self.calls.append(len(audio))
        return f"utterance of {len(audio) / 16000:.1f} s", 0.1


def feed(ears, level, seconds, talking_flag, start_t):
    block = 512
    n = int(seconds * 16000 / block)
    t = start_t
    for _ in range(n):
        talking_flag["on"] = talking_flag.get("on", False)
        chunk = np.full(block, level, np.float32)
        ears.process_block(chunk, level, t)
        t += block / 16000
    return t


def test_vad_robot_voice_barge_in_and_motor_noise():
    cfg = load_config()
    cfg["listen"] = {"silence_s": 0.5, "barge_factor": 2.5, "start_factor": 3.0}
    talking = {"on": False}
    heard, barges = [], []
    whisper = FakeWhisper()
    ears = ListeningEars(cfg, whisper, heard.append, is_talking=lambda: talking["on"],
                         on_barge_in=lambda: barges.append(1))
    ears.start = None                                  # no microphone thread in this test
    t = feed(ears, 0.004, 1.0, talking, 0.0)           # quiet room
    talking["on"] = True
    t = feed(ears, 0.05, 1.5, talking, t)              # the robot speaks (its voice at the mic)
    assert not ears.vad.started and not barges         # its own voice is not a sentence
    t = feed(ears, 0.20, 0.8, talking, t)              # you talk clearly louder: barge-in
    assert barges == [1] and ears.active
    talking["on"] = False
    t = feed(ears, 0.004, 0.7, talking, t)             # you stop talking
    utt = ears._work.get(timeout=1)
    assert utt.barge_in and 0.7 < len(utt.audio) / 16000 < 2.0
    # motor noise rises slowly: the room level follows, so it does not start a sentence
    for lvl in np.linspace(0.004, 0.02, 120):
        t = feed(ears, float(lvl), 0.064, talking, t)
    assert not ears.vad.started
    t = feed(ears, 0.12, 0.6, talking, t)              # a real sentence above the motor noise
    t = feed(ears, 0.02, 0.7, talking, t)
    assert ears._work.get(timeout=1) is not None


def test_vad_config_from_yaml():
    vc = vad_config(load_config())
    assert vc.barge_in and vc.silence_s == 0.7 and vc.rate == 16000


# ============================================================== mouth ===
class SlowVoice:
    def __init__(self):
        self.spoken, self.stopped = [], 0
        self._cut = threading.Event()

    def say(self, text):
        self._cut.clear()
        self.spoken.append(text)
        self._cut.wait(0.3)

    def stop(self):
        self.stopped += 1
        self._cut.set()


def test_mouth_priorities_interrupt_and_hold():
    v = SlowVoice()
    hold = {"on": False}
    m = Mouth(v, hold=lambda: hold["on"]).start()
    try:
        m.say("one")
        m.say("announcement", LOW)
        m.say("two")
        assert wait_for(lambda: v.spoken == ["one"])
        m.say_now("I stopped.")                     # interrupts "one", drops the queue, goes first
        assert wait_for(lambda: "I stopped." in v.spoken)
        assert v.spoken == ["one", "I stopped."] and v.stopped >= 1
        assert m.wait_quiet(3)
        m.say("three")
        m.say("news", LOW)
        assert wait_for(lambda: v.spoken[-1] == "three")
        m.interrupt()                               # barge-in: stop talking, drop announcements
        assert m.wait_quiet(3) and "news" not in v.spoken
        hold["on"] = True                           # you are talking: nothing new starts
        m.say("later")
        time.sleep(0.3)
        assert "later" not in v.spoken
        hold["on"] = False
        assert wait_for(lambda: "later" in v.spoken)
        assert any("I stopped." in s for s in m.recent(10))
        assert NORMAL == 1 and SAFETY == 0
    finally:
        m.stop()


def test_agent_with_mouth_streams_and_logs_latency(tmp_path):
    """With the mouth, the first sentence of a reply carries the time you stopped talking."""
    cfg = load_config()
    eyes = SimEyes(dict(zip(HOLES, ["red", "", "", ""])))
    started = []
    m = Mouth(Lines(), on_start=lambda t: started.append(t)).start()
    agent = Agent(cfg, eyes, SimArm(eyes), m, FakeLLM([reply("chat", "Hello! Nice to meet you.")]),
                  log_dir=tmp_path, sync=False)
    t_heard = time.monotonic()
    agent.handle("hello", t_heard=t_heard)
    assert m.wait_quiet(3)
    assert started[0].meta["latency"] and started[0].meta["t_heard"] == t_heard
    m.stop()
    agent.close()


def test_eval_scoring():
    from robot.tools.eval_agent import score
    colors = {"top left": "red", "top right": "blue", "bottom left": "red", "bottom right": "green"}
    case = {"expect": {"action": "plan", "by_color": [["red", 1], ["red", 1], ["blue", 2], ["green", 2]]}}

    def got(*steps, action="plan"):
        return {"action": action, "steps": list(steps), "mode": "add", "say": ""}
    assert score(case, got(("top left", 1), ("bottom left", 1), ("top right", 2), ("bottom right", 2)),
                 colors)[0] == "correct"
    assert score(case, got(("top left", 1), ("bottom left", 1), ("bottom right", 2)), colors)[0] == "incomplete"
    assert score(case, got(("top left", 2), ("bottom left", 1), ("bottom right", 2)), colors)[0] == "wrong_move"
    assert score(case, got(action="ask"), colors)[0] == "asked"
    exact = {"expect": {"action": "plan", "steps": [["top left", 2], ["bottom right", 2]]}}
    assert score(exact, got(("top left", 2)), colors)[0] == "incomplete"
    assert score(exact, got(("top left", 1)), colors)[0] == "wrong_move"
    assert score({"expect": {"action": "ask"}}, got(("top left", 1)), colors)[0] == "wrong_move"


class _FakeKokoro:
    """Takes make_s seconds to 'make' 0.02 s of silent audio, and remembers what it made."""

    def __init__(self, make_s=0.05):
        self.made, self.make_s = [], make_s

    def create(self, text, voice=None, speed=1.0, lang=None):
        import numpy as np
        time.sleep(self.make_s)
        self.made.append(text)
        return np.zeros(20, dtype="float32"), 1000          # 0.02 s of "audio"


def _fake_voice(make_s=0.05):
    from robot.senses.speech import Voice
    v = Voice({"tts": {}})
    v.engine, v._kokoro, v.muted = "kokoro", _FakeKokoro(make_s), True
    return v


def test_voice_pieces():
    from robot.senses.speech import Voice
    assert Voice.parts("Okay. I will put it in bin 2!") == ["Okay.", "I will put it in bin 2!"]
    long = "I see a red pill in the top left hole and a blue pill in the bottom left hole."
    assert Voice.parts(long) == ["I see a red pill in the top left hole,", "and a blue pill in the bottom left hole."]
    assert Voice.parts("Short and sweet.") == ["Short and sweet."]
    assert Voice.parts("") == []


def test_voice_makes_ahead_and_uses_fixed_sentences():
    v = _fake_voice()
    v.warm()
    assert "I stopped." in v._fixed
    v._kokoro.made.clear()
    v.prepare("Okay. I will put it in bin 2.")
    v.say("Okay. I will put it in bin 2.")
    v.say("I stopped.")
    # "Okay." and "I stopped." are fixed: never made again; the other piece was made once
    assert v._kokoro.made == ["I will put it in bin 2."]
    assert v._ready == {}
    v.close()


def test_voice_stop_does_not_wait_for_a_slow_piece():
    import threading
    v = _fake_voice(make_s=1.5)
    t = threading.Thread(target=v.say, args=("This piece is slow to make.",))
    t0 = time.monotonic()
    v.prepare("This piece is slow to make.")
    t.start()
    time.sleep(0.2)
    v.stop()
    t.join(3)
    assert not t.is_alive() and time.monotonic() - t0 < 1.2
    v.close()


def test_mouth_prepares_normal_but_not_safety_sentences():
    from robot.senses.mouth import Mouth

    class Rec:
        def __init__(self):
            self.prepared, self.forgot, self.said = [], [], []

        def prepare(self, text):
            self.prepared.append(text)

        def forget(self, text):
            self.forgot.append(text)

        def say(self, text):
            self.said.append(text)
    r = Rec()
    m = Mouth(r)                                      # not started: nothing is spoken yet
    m.say("Okay. I will do it.")
    m.say("The scene changed.", Mouth.LOW)
    m.say_now("I stopped.")
    assert r.prepared == ["Okay. I will do it.", "The scene changed."]
    assert sorted(r.forgot) == ["Okay. I will do it.", "The scene changed."]


def test_vlm_is_not_asked_while_the_arm_moves():
    """The VLM shares the VLA's GPU (VLA 485 ms alone, 1023 ms while the VLM works)."""
    from robot.senses.perception import Eyes

    class VLM:
        enabled = True
    cfg = {"vlm": {"pause_while_arm_moves": True}, "perception": {}, "scene": {"holes": HOLES}}
    eyes = Eyes.__new__(Eyes)                 # only the VLM gate is tested, no scene file needed
    eyes.cfg, eyes.vlm, eyes.vlm_skipped = cfg, VLM(), 0
    moving = {"now": False}
    eyes.vlm_paused = lambda: moving["now"]
    assert eyes.vlm_ok()
    moving["now"] = True
    assert not eyes.vlm_ok() and eyes.vlm_skipped == 1
    cfg["vlm"]["pause_while_arm_moves"] = False
    assert eyes.vlm_ok()
