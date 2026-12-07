"""Robot test 7 Dec afternoon (logs/session_20261207_151506.jsonl): what went wrong, now as tests.

The LLM answers below are the ones it really gave in that session.
Simulated arm, fake LLM: no robot, camera, GPU or Ollama.
"""
from robot.senses.perception import Spot
from tests.test_agent import make, plan, reply, wait_for

# holder: top left red, top right blue, bottom left blue, bottom right red; outside: a red pill in
# bin 2, a blue pill lying on the table near bin 1, a blue pill lying on top of the holder
LAYOUT = ["red", "blue", "blue", "red"]
OUTSIDE = [Spot("bin 2", "red", 160, 200), Spot("table", "blue", 230, 330, near="bin 1", elong=2.4),
           Spot("table", "blue", 455, 215, detail="holder top", elong=2.6)]


def scene(answers, layout=LAYOUT, outside=OUTSIDE, **opts):
    agent, arm, voice, eyes, llm = make(layout, answers, **opts)
    real = eyes.look

    def look(*a, **k):
        sc = real(*a, **k)
        sc.spots, sc.spots_known = list(outside), True
        return sc
    eyes.look = look
    return agent, arm, voice, eyes, llm


# ======================================================== questions about the table ===
def test_how_many_counts_everything_it_sees():
    agent, arm, voice, eyes, llm = scene([])
    agent.handle("How many red pills are there in the environment?")
    assert voice.lines[-1] == "Three red pills - in the top left and bottom right holes and one in bin 2." and not llm.users
    agent.handle("Can you see how many blue pills are there?")
    assert voice.lines[-1].startswith("Four blue pills") and not llm.users
    agent.close()


def test_is_there_a_pill_in_the_holder():
    agent, arm, voice, eyes, llm = scene([])
    agent.handle("Is there any red pill in the pill holder?")
    assert voice.lines[-1] == "Yes, two: in the top left and bottom right holes." and not arm.moves
    agent.handle("Is there a green pill?")
    assert voice.lines[-1] == "No, I don't see any green pill."
    agent.handle("Where is the blue pill near bin 1?")
    assert voice.lines[-1] == "The blue pill is lying on the table near bin 1." or "near bin 1" in voice.lines[-1]
    agent.close()


def test_what_is_in_the_holder_and_the_bins():
    agent, arm, voice, eyes, llm = scene([])
    agent.handle("What is in the holder?")
    assert voice.lines[-1] == ("In the holder: two red pills and two blue pills. And a blue pill lying on top of it."
                               ) or voice.lines[-1].startswith("In the holder:")
    agent.handle("What is in bin 2?")
    assert voice.lines[-1] == "In bin 2: a red pill."
    agent.close()


def test_a_correction_makes_it_look_again_not_move():
    agent, arm, voice, eyes, llm = scene([plan(("bottom left", 1), ("bottom left", 2), ("top right", 1))])
    agent.greet()
    agent.handle("No, there are total 3 blue pills.")
    assert not arm.moves and not llm.users
    assert voice.lines[-1].startswith("You're right, I looked again")
    agent.close()


# ======================================================== the pill the person means ===
def test_the_blue_pill_near_bin_1_is_not_taken_from_a_hole():
    """'Put the blue pill near the bin 1 to bin 1.' moved the blue pill from the bottom left HOLE."""
    agent, arm, voice, eyes, llm = scene([plan(("bottom left", 1))])
    agent.handle("Put the blue pill near the bin 1 to bin 1.")
    assert not arm.moves
    assert voice.lines[-1].startswith("The blue one is lying on the table near bin 1. I can't pick it up there yet")
    agent.close()


def test_the_pill_on_top_of_the_holder():
    agent, arm, voice, eyes, llm = scene([plan(("top right", 2))])
    agent.handle("Put the blue one on top of the holder into bin 2.")
    assert not arm.moves and "on top of the holder" in voice.lines[-1]
    agent.close()


def test_a_place_with_no_such_pill():
    agent, arm, voice, eyes, llm = scene([plan(("top left", 2))])
    agent.handle("Put the red pill on the floor in bin 2.")
    assert not arm.moves and voice.lines[-1].startswith("I don't see a red pill on the floor.")
    agent.close()


def test_a_pill_already_in_a_bin_is_not_taken_out():
    agent, arm, voice, eyes, llm = scene([plan(("top left", 1))])
    agent.handle("Take the red pill from bin 2 and put it in bin 1.")
    assert not arm.moves
    agent.close()


# ======================================================== counts per bin ===
def test_one_red_one_blue_in_bin_2_and_the_other_two_in_bin_1():
    """The LLM's plan was right; a false "blue pills go to bin 2" check made it ask "Which one?" in a loop."""
    agent, arm, voice, eyes, llm = scene([plan(("top left", 2), ("top right", 2), ("bottom left", 1), ("bottom right", 1))])
    agent.handle("Okay. One red pill and one blue pill in bin 2 and other two pills in bin 1.")
    got = sorted((c, b) for c, h, b in arm.moves)
    assert got == [("blue", 1), ("blue", 2), ("red", 1), ("red", 2)]
    agent.close()


def test_the_other_two_even_if_the_llm_gets_it_wrong():
    agent, arm, voice, eyes, llm = scene([plan(("top left", 2), ("bottom right", 2), ("top left", 1), ("bottom right", 1))])
    agent.handle("One red pill and one blue pill in bin 2 and the other two in bin 1.")
    got = sorted((c, b) for c, h, b in arm.moves)
    assert got == [("blue", 1), ("blue", 2), ("red", 1), ("red", 2)]
    agent.close()


def test_that_red_one_with_one_red_pill_left():
    """'So, pick that red one and put it in bin 1.' - the LLM named an empty hole, then it asked."""
    agent, arm, voice, eyes, llm = scene([plan(("bottom left", 1)), reply("chat", "Which pill?")],
                                         layout=["", "", "", "red"], outside=[])
    agent.handle("So, pick that red one and put it in bin 1.")
    assert arm.moves == [("red", "bottom right", 1)]
    agent.close()


# ======================================================== memory ===
def test_continue_the_previous_task_is_understood():
    from robot.brain.agent import _CONTINUE, normalise_text
    for s in ("Continue the previous task.", "continue the last task", "Carry on with the task",
              "yes continue", "finish the remaining steps", "continue"):
        assert _CONTINUE.match(normalise_text(s)), s


def test_a_request_while_stopped_is_done_after_go_home():
    agent, arm, voice, eyes, llm = scene([plan(("top right", 2)), reply("home", "")], outside=[])
    agent.hands.stopped = True
    arm.ready = lambda: "stopped"
    agent.handle("Pick the blue pill and put it in bin 2.")
    assert voice.lines[-1] == "My arm is stopped. Say go home first, then I'll do that." and not arm.moves
    arm.ready = lambda: None
    agent.hands.stopped = False
    agent.handle("Go home.")
    assert wait_for(lambda: any(l.startswith("I'm back. Shall I now") for l in voice.lines))
    agent.handle("yes")
    assert arm.moves == [("blue", "top right", 2)]
    agent.close()


def test_the_same_question_is_never_asked_twice_in_a_row():
    agent, arm, voice, eyes, llm = scene([reply("ask", "Into which bin should I put the blue pill, 1 or 2?"),
                                          reply("ask", "Into which bin should I put the blue pill, 1 or 2?")],
                                         layout=["", "blue", "", ""], outside=[])
    agent.handle("Put the blue pill away.")
    agent.handle("I don't know.")
    assert voice.lines[-1] != voice.lines[-2]
    agent.close()


# ======================================================== 7 Dec 15:51 session ===
def test_go_home_while_moving_stops_and_goes_home_and_continue_finishes():
    """'Go home.' while the arm moved got 'I am still moving. Say stop first ...'."""
    agent, arm, voice, eyes, llm = scene([plan(("top left", 1), ("bottom right", 1)), reply("home", "")],
                                         outside=[], sync=False, move_s=2.0)
    agent.handle("put the red pills in bin 1")
    assert wait_for(arm.busy, 3)
    agent.handle("Go home.")
    assert any(l.startswith("Okay. I stop and go back to my rest pose") for l in voice.lines)
    assert wait_for(lambda: arm.homes >= 1, 8)
    agent.handle("Continue.")
    assert wait_for(lambda: ("red", "bottom right", 1) in arm.moves, 12)
    agent.close()


def test_yes_to_try_again_while_stopped_is_remembered():
    agent, arm, voice, eyes, llm = scene([reply("home", "")], layout=["red", "", "", ""], outside=[])
    agent._offer_retry([{"hole": "top left", "bin": 1, "color": "red"}])
    agent.hands.stopped = True
    agent.handle("Yeah, I told you.")
    assert voice.lines[-1] == "My arm is stopped. Say go home first, then I'll do that." and not arm.moves
    agent.hands.stopped = False
    agent.handle("Go home.")
    assert wait_for(lambda: any(l.startswith("I'm back. Shall I now") for l in voice.lines))
    agent.handle("yes")
    assert arm.moves == [("red", "top left", 1)]
    agent.close()


def test_a_pill_outside_is_announced_only_when_the_vlm_confirms_it():
    from robot.senses.live import Announcer, LivePerception
    from tests.test_live import Clock, Mouth, setup
    cfg, table, eyes = setup({"top left": "red"})
    cfg["live"].update(announce_gap_s=0)
    live = LivePerception(eyes, table, cfg)
    mouth = Mouth()
    verdict = {}
    ann = Announcer(cfg, live, mouth, confirmed=lambda key: verdict.get(key[1]))
    c = Clock(live, table, ann).run(6)
    table.drop("yellow")
    c.run(60)
    assert mouth.lines == []                      # not checked yet: wait
    verdict["yellow"] = False                     # the VLM: "reflection"
    c.run(60)
    assert mouth.lines == []
    table.drop("green")
    verdict["green"] = True
    c.run(60)
    assert len(mouth.lines) == 1 and "green" in mouth.lines[0] and "yellow" not in mouth.lines[0]


def test_the_other_ones_means_every_pill_left_whatever_its_colour():
    agent, arm, voice, eyes, llm = scene([plan(("top right", 2))], layout=["", "", "blue", "red"], outside=[])
    agent.handle("Put the other ones in bin 2.")
    assert sorted(arm.moves) == [("blue", "bottom left", 2), ("red", "bottom right", 2)]
    agent.close()


def test_a_correction_counts_only_the_place_it_names():
    agent, arm, voice, eyes, llm = scene([])
    agent.greet()
    agent.handle("Look again, there are 2 blue pills in the holder.")
    assert voice.lines[-1].startswith("You're right, I looked again: two blue pills - in the top right and bottom left holes")


def test_no_not_that_one_is_not_a_scene_correction():
    from robot.brain.scene_talk import is_correction
    assert is_correction("No, not that pill, the other one.") is None
    assert is_correction("No, there are total 3 blue pills.") == ("blue", 3)
    assert is_correction("You missed one red pill") is not None
