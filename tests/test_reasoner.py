"""Understanding v2 (8 Dec): the reasoner's MECHANISMS - world model, hard checks, the independent
second reading, proposals, the look tool, memory with reasons - and the pick check of the hands.

What sentences MEAN is not tested here (no fixed rules exist for that any more): that is measured
against the real LLM with held-out sentences, `python main.py eval-reasoner`.
Simulated arm, fake LLM: no robot, camera, GPU or Ollama.
"""
from types import SimpleNamespace

from robot.body.hands import still_holds
from robot.brain.reasoner import (GOAL_SCHEMA, PLAN_SCHEMA, Reasoner, bins_said, hard_problems, parse_decision,
                                  world_from_view)
from robot.senses.perception import Hole
from robot.senses.scene_vlm import SceneReading, Thing
from tests.test_agent import HOLES, Lines, wait_for

from robot.body.sim import SimArm, SimEyes
from robot.brain.agent import Agent
from robot.config import load_config


def move(*pairs, action="move", think="", say=""):
    return {"think": think, "action": action, "moves": [{"pill": p, "bin": b} for p, b in pairs],
            "mode": "add", "say": say}


def answer(say, action="answer"):
    return {"think": "", "action": action, "moves": [], "mode": "add", "say": say}


def goal(*entries, open_=False):
    return {"think": "", "into": [{"bin": b, "color": c, "count": n} for b, c, n in entries], "open": open_}


class FakeMind:
    """Planner and second reading answer from their own lists (told apart by the JSON schema)."""
    enabled = True

    def __init__(self, plans, goals=()):
        self.plans, self.goals = list(plans), list(goals)
        self.users, self.goal_users = [], []

    def chat_json(self, system, user, images=None, history=None, schema=None):
        if schema is GOAL_SCHEMA:
            self.goal_users.append(user)
            return self.goals.pop(0) if self.goals else None
        self.users.append(user)
        return self.plans.pop(0) if self.plans else None


def world(layout, elsewhere=(), waiting=(), active=None, last_bin=None, history=(), question=""):
    table = {h: {"occupied": bool(c), "color": c or None, "uncertain": False} for h, c in zip(HOLES, layout)}
    color = dict(zip(HOLES, layout))
    view = SimpleNamespace(holes=HOLES, n_bins=2, table=table, arm="idle at its rest pose", question=question,
                           active={"hole": active[0], "bin": active[1], "color": color[active[0]]} if active else None,
                           waiting=[{"hole": h, "bin": b, "color": color[h]} for h, b in waiting],
                           history=list(history), last_bin=last_bin, outside=[])
    things = [Thing(color=c, on=on, where=w) for c, on, w in elsewhere]
    return world_from_view(view, SceneReading(things=things))


# =========================================================== world model ===
def test_world_model_ids_places_counts_and_what_can_be_picked():
    w = world(["red", "", "red", "blue"], elsewhere=[("green", "bin 1", "in bin 1"),
                                                     ("yellow", "table", "on the table near bin 2"),
                                                     ("red", "floor", "on the floor")],
              active=("top left", 2), waiting=[("bottom right", 1)])
    ids = {o.id: o for o in w.objs}
    assert [o.color for o in w.objs] == ["red", "red", "blue", "green", "yellow", "red"]
    assert ids["P1"].status.startswith("MOVING NOW") and ids["P3"].status == "waiting -> bin 1"
    assert ids["P2"].pickable and not ids["P4"].pickable and "already in a bin" in ids["P4"].why_not
    assert "only learned" in ids["P5"].why_not and "floor" in ids["P6"].why_not
    assert w.waiting == [("P3", 1)]
    c = w.counts()
    assert c["holder"]["red"] == 2 and c["bin 1"]["green"] == 1 and c["table"]["yellow"] == 1
    text = w.text()
    assert "P2 red in the bottom left hole - can pick" in text
    assert "bin 2: nothing" in text and "all places together:" in text and "(6 pills)" in text


def test_pick_anywhere_makes_table_pills_pickable_with_a_spot_target():
    table = {h: {"occupied": False} for h in HOLES}
    view = SimpleNamespace(holes=HOLES, n_bins=2, table=table, waiting=[], active=None, history=[], outside=[])
    reading = SceneReading(things=[Thing(color="blue", on="table", where="on the table", x=200, y=300),
                                   Thing(color="red", on="table", where="far away", x=5, y=5)])
    w = world_from_view(view, reading, picks_anywhere=True, reachable=lambda x, y: x > 50)
    assert w.objs[0].pickable and w.objs[0].target.startswith("spot:")
    assert not w.objs[1].pickable and "reach" in w.objs[1].why_not
    assert w.objs[0].step(2) == {"hole": w.objs[0].target, "bin": 2, "color": "blue", "where": "on the table"}


# ========================================================== hard checks ===
def test_hard_checks_are_about_feasibility_not_meaning():
    w = world(["red", "red", "", "blue"], elsewhere=[("green", "bin 1", "in bin 1")], active=("top left", 1))

    def problems(data, text="x"):
        return hard_problems(parse_decision(data, w), w, text)
    assert problems(move(("P2", 2))) == []
    assert any("not a pill id" in p for p in problems(move(("P9", 2))))
    assert any("cannot be picked" in p for p in problems(move(("P4", 2))))           # in a bin
    assert any("moved right now" in p for p in problems(move(("P1", 2))))
    assert any("twice" in p for p in problems(move(("P2", 2), ("P2", 1))))
    assert any("does not exist" in p for p in problems(move(("P2", 3))))
    assert any("go home" in p for p in problems(answer("", action="home"), "how are you?"))
    assert problems(answer("", action="home"), "go back home please") == []
    assert any("promise" in p for p in problems(answer("I will put the red pill in bin 2.")))


def test_bins_said_policy():
    w = world(["red", "blue", "", ""])
    assert bins_said("put the red one in bin 2", w) == {2}
    assert bins_said("tidy them up", w) == set()
    assert bins_said("the blue one into the other bin", w) is None          # the LLM resolves it
    w.last_bin = 1
    assert bins_said("now the blue one", w) == {1}


# ============================================== the loop: two readings ===
def test_plans_that_agree_with_the_second_reading_move():
    w = world(["red", "red", "red", "blue"])
    mind = FakeMind([move(("P4", 2))], [goal((2, "blue", 1))])
    d = Reasoner(mind, 2).decide("the one that is different goes to bin 2", w)
    assert d.action == "move" and [(o.id, b) for o, b in d.moves] == [("P4", 2)]
    assert len(mind.users) == 1 and len(mind.goal_users) == 1
    assert "COUNTS" in mind.goal_users[0] and "P4 blue" in mind.goal_users[0]


def test_a_disagreement_goes_back_to_the_planner_once():
    w = world(["red", "red", "red", "blue"])
    mind = FakeMind([move(("P1", 2)), move(("P4", 2))], [goal((2, "blue", 1))])
    d = Reasoner(mind, 2).decide("the one that is different goes to bin 2", w)
    assert d.action == "move" and [(o.id, b) for o, b in d.moves] == [("P4", 2)]
    assert "independent reading of the request expects: bin 2: 1 blue" in d.trace["problems"][0][0]


def test_a_plan_kept_against_the_second_reading_is_proposed():
    """The planner saw the other reading and kept its plan: measured 8 Dec, it was right in 3 of 4
    such cases - so the robot proposes it (one yes runs it), nothing moves before that."""
    w = world(["red", "red", "red", "blue"])
    mind = FakeMind([move(("P1", 2)), move(("P2", 2))], [goal((2, "blue", 1))])
    d = Reasoner(mind, 2).decide("the one that is different goes to bin 2", w)
    assert d.action == "propose" and d.trace.get("kept")
    assert "QUOTE the exact words" in d.trace["problems"][0][0]


def test_a_planner_that_keeps_changing_its_mind_asks_which_is_meant():
    """8 Dec ("order 1 out" = odd one out, misheard): a person would ask - with both readings."""
    w = world(["red", "red", "red", "blue"])
    mind = FakeMind([move(("P1", 2)), move(("P4", 1)), move(("P2", 2))], [goal((2, "blue", 1))])
    d = Reasoner(mind, 2).decide("the one that is different goes to bin 2", w)
    assert d.action == "ask" and not d.moves
    assert d.say == "Do you mean the red one into bin 2, or the blue one into bin 2?"


def test_a_queue_change_never_drops_a_waiting_pill_on_a_guess():
    w = world(["", "red", "", "blue"], waiting=[("bottom right", 2), ("top right", 2)])
    drop = {**move(("P1", 2)), "mode": "replace"}
    keep = {**move(("P1", 2), ("P2", 2)), "mode": "replace"}
    mind = FakeMind([drop, keep], [goal(open_=True), goal((2, "red", 1), (2, "blue", 1))])
    d = Reasoner(mind, 2).decide("do the red one first", w)
    assert "drops waiting steps (P2)" in d.trace["problems"][0][0]
    assert [(o.color, b) for o, b in d.moves] == [("red", 2), ("blue", 2)]


def test_a_queue_change_is_checked_against_the_waiting_steps():
    """A reorder must keep every waiting pill ("do the red one first" dropped the blue one)."""
    w = world(["", "red", "", "blue"], waiting=[("bottom right", 2), ("top right", 2)])
    replace = {**move(("P1", 2)), "mode": "replace"}
    fixed = {**move(("P1", 2), ("P2", 2)), "mode": "replace"}
    mind = FakeMind([replace, fixed], [goal((2, "red", 1), (2, "blue", 1))])
    d = Reasoner(mind, 2).decide("do the red one first", w)
    assert d.mode == "replace" and [(o.color, b) for o, b in d.moves] == [("red", 2), ("blue", 2)]


def test_open_requests_are_not_compared():
    w = world(["red", "blue", "green", "yellow"])
    mind = FakeMind([move(("P1", 1), ("P2", 1), ("P3", 2), ("P4", 2))], [goal(open_=True)])
    d = Reasoner(mind, 2).decide("split them evenly between bin 1 and bin 2", w)
    assert d.action == "move" and len(d.moves) == 4


def test_a_bin_nobody_said_becomes_a_proposal():
    w = world(["red", "blue", "", ""])
    mind = FakeMind([move(("P1", 1), ("P2", 2))], [goal(open_=True)])
    d = Reasoner(mind, 2).decide("tidy them up", w)
    assert d.action == "propose" and d.trace["proposed"] == "no bin said"


def test_an_impossible_plan_is_explained_not_done():
    w = world(["red", "", "", ""], elsewhere=[("blue", "bin 2", "in bin 2")])
    mind = FakeMind([move(("P2", 1)), move(("P2", 1)), move(("P2", 1))])
    d = Reasoner(mind, 2).decide("move the blue one to bin 1", w)
    assert d.action == "answer" and not d.moves
    assert d.say == "The blue pill is in bin 2. I can't pick it up: it is already in a bin."
    mind = FakeMind([move(("P9", 1)), move(("P9", 1)), move(("P9", 1))])
    d = Reasoner(mind, 2).decide("move the purple one to bin 1", w)
    assert d.action == "ask" and not d.moves


def test_garbage_from_the_llm_never_moves_anything():
    d = Reasoner(FakeMind([{"nonsense": 1}, None]), 2).decide("put red in bin 1", world(["red", "", "", ""]))
    assert d.action == "ask" and d.trace.get("failed")


# ================================================================ agent ===
def make(layout, plans, goals=(), **opts):
    cfg = load_config()
    cfg["agent"].update({"understanding": "reasoner", **opts})
    eyes = SimEyes(dict(zip(HOLES, layout)))
    arm = SimArm(eyes)
    voice = Lines(arm)
    mind = FakeMind(plans, goals)
    agent = Agent(cfg, eyes, arm, voice, mind, sync=True)
    return agent, arm, voice, eyes, mind


def test_agent_moves_the_planned_pills_and_remembers_why():
    agent, arm, voice, eyes, mind = make(["red", "red", "red", "blue"],
                                         [move(("P4", 2), think="Three red and one blue: blue is the odd one."),
                                          answer("Because it was the only blue one.")],
                                         [goal((2, "blue", 1))])
    agent.handle("put the odd one in bin 2")
    assert arm.moves == [("blue", "bottom right", 2)]
    agent.handle("why did you pick that one?")
    assert "why: Three red and one blue" in mind.users[-1]          # the memory the LLM sees
    assert voice.lines[-1] == "Because it was the only blue one."
    agent.close()


def test_a_proposal_runs_on_yes():
    agent, arm, voice, eyes, mind = make(["red", "blue", "", ""], [move(("P1", 1), ("P2", 2), action="propose")],
                                         [goal(open_=True)])
    agent.handle("tidy up please")
    assert not arm.moves and voice.lines[-1] == "Shall I put the red pill in bin 1 and the blue pill in bin 2?"
    agent.handle("yes")
    assert sorted(arm.moves) == [("blue", "top right", 2), ("red", "top left", 1)]
    agent.close()


def test_a_no_with_a_correction_goes_to_the_reasoner():
    agent, arm, voice, eyes, mind = make(["red", "blue", "", ""],
                                         [move(("P1", 1), ("P2", 2), action="propose"), move(("P1", 2), ("P2", 2))],
                                         [goal(open_=True), goal((2, "red", 1), (2, "blue", 1))])
    agent.handle("tidy up please")
    agent.handle("no, put both of them into bin 2")
    assert "YOU PROPOSED" in mind.users[-1] or "YOUR OPEN QUESTION" in mind.users[-1]
    assert sorted(arm.moves) == [("blue", "top right", 2), ("red", "top left", 2)]
    agent.close()


def test_look_tool_reads_again_and_decides_again():
    agent, arm, voice, eyes, mind = make(["green", "red", "", ""],
                                         [answer("", action="look"), answer("I looked again: I see one green pill.")])
    fresh = []
    real = agent._reading
    agent._reading = lambda fresh_=False, **k: (fresh.append(k.get("fresh", fresh_)), real(**k))[1]
    agent.handle("you missed one, there are two green pills")
    assert True in fresh and "You just looked again carefully" in mind.users[-1]
    assert voice.lines[-1] == "I looked again: I see one green pill."
    agent.close()


def test_stop_and_yes_no_stay_fixed_code():
    agent, arm, voice, eyes, mind = make(["red", "", "", ""], [])
    agent.handle("thanks")
    assert voice.lines[-1] == "You're welcome." and not mind.users
    agent.close()


# =========================================================== hands: retry ===
def test_an_emptied_hole_with_glare_is_not_a_missed_pill():
    """8 Dec: after the blue pill was in bin 2, the emptied hole read "white" -> the arm went back
    into the empty hole."""
    assert not still_holds(Hole("bottom left", occupied=True, color="white", uncertain=True), "blue", None)
    assert not still_holds(Hole("bottom left", occupied=True, color=None), "blue", None)
    assert still_holds(Hole("bottom left", occupied=True, color="blue"), "blue", None)
    assert still_holds(Hole("bottom left", occupied=True, color="purple"), "blue", None)      # tilted
    assert not still_holds(Hole("bottom left", occupied=True, color="purple"), "blue", True)  # seen in the bin
    assert still_holds(Hole("bottom left", occupied=True, color="white"), "white", None)      # a white pill
    assert not still_holds(Hole("bottom left", occupied=True, color="white"), "white", True)


def test_the_hands_do_not_retry_into_an_emptied_hole():
    cfg = load_config()
    cfg["agent"]["understanding"] = "legacy"
    eyes = SimEyes(dict(zip(HOLES, ["", "", "blue", ""])))
    arm = SimArm(eyes)
    real_result = arm._result

    def result(hole, bin_):
        code = real_result(hole, bin_)
        eyes.layout[hole] = "white"                   # the camera reads glare in the emptied hole
        eyes.uncertain.add(hole)
        return code
    arm._result = result
    voice = Lines(arm)
    agent = Agent(cfg, eyes, arm, voice, None, sync=True)
    agent.hands.add([{"hole": "bottom left", "bin": 2, "color": "blue"}], "test")
    assert wait_for(lambda: agent.hands.history, 5)
    r = agent.hands.history[-1]
    assert r["outcome"] == "done" and r["attempts"] == 1 and arm.moves == [("blue", "bottom left", 2)]
    agent.close()


def test_the_robot_never_claims_a_move_that_did_not_happen():
    """8 Dec eval: "the bottom left one" -> "I've placed two red pills in bin 1 ..." (nothing had moved)."""
    w = world(["red", "red", "red", "blue"])
    d = parse_decision(answer("I've placed two red pills in bin 1 and one in bin 2."), w)
    assert any("Never claim a move" in p for p in hard_problems(d, w, "the bottom left one"))
    w.memory = ['asked "put red in bin 2" -> red top left -> bin 2: done']
    assert hard_problems(parse_decision(answer("I've put the red one into bin 2."), w), w, "what did you do?") == []


def test_a_proposal_never_drops_a_waiting_pill_silently():
    w = world(["", "red", "", "blue"], waiting=[("bottom right", 2), ("top right", 2)])
    drop = {**move(("P1", 2)), "mode": "replace"}
    mind = FakeMind([drop, drop, drop], [goal(open_=True), goal(open_=True), goal(open_=True)])
    d = Reasoner(mind, 2).decide("do the red one first", w)
    assert d.action == "ask" and d.say == "Should I still move the blue one into bin 2 afterwards?"


def test_a_kept_plan_is_proposed_even_when_the_other_reading_moves_nothing():
    """10 Dec robot test: "pick the odd one out color from the holder and put in the bin 1" - the second
    reading claimed "there are no red pills in the holder" (wrong), the planner kept its right plan,
    and the robot asked "Is there anything you want me to move?". A kept plan is proposed."""
    w = world(["blue", "blue", "blue", "red"])
    odd = move(("P4", 1))
    mind = FakeMind([odd, odd], [goal()])
    d = Reasoner(mind, 2).decide("pick the odd one out color from the holder and put in the bin 1", w)
    assert d.action == "propose" and [(o.color, b) for o, b in d.moves] == [("red", 1)]


def test_a_planner_that_changes_its_mind_against_a_nothing_reading_asks():
    """ "Don't put the top left pill in bin 1." - one reading: nothing moves; the planner keeps changing."""
    w = world(["red", "red", "blue", "blue"])
    mind = FakeMind([move(("P1", 2), ("P2", 1)), move(("P3", 2)), move(("P4", 1))], [goal()])
    d = Reasoner(mind, 2).decide("Don't put the top left pill in bin 1.", w)
    assert d.action == "ask" and not d.moves and d.say == "Okay. Is there anything you want me to move?"


def test_cancel_with_nothing_waiting_speaks_the_answer():
    agent, arm, voice, eyes, mind = make(["red", "blue", "", ""],
                                         [answer("I will not move the top left pill to bin 1.", action="cancel")])
    agent.handle("Don't put the top left pill in bin 1.")
    assert voice.lines[-1] == "I will not move the top left pill to bin 1." and not arm.moves
    agent.close()
