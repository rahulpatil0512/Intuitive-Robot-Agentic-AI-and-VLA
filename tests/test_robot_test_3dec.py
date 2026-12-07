"""Fixes after the robot test of 3 Dec 2026 (ACT / Diffusion / app session, logs/session_20261203_130329).

1. Only the first pick moved: every recording started with EMPTY bins, so the models learned
   "a pill in a bin + arm at rest = done". The policy now sees empty bins until the arm leaves rest.
2. "Put one red pill and one blue pill in bin 1" -> "which red one?" -> "Your choice." asked the
   same again; "Bottom left." moved only the red pill (the blue one was forgotten).
3. "Put the blue pill in bin 1." -> "I do not see a blue pill" with a blue pill in the holder.
4. "Stop" -> "Go home" -> "Then continue the action." -> "There is nothing waiting to continue."
Simulated arm, fake LLM: no robot, camera, GPU or Ollama.
"""
import numpy as np

from tests.test_agent import make, plan, reply, wait_for


# ============================================== 1. empty bins for the policy ===
def test_plugin_shows_empty_bins_only_when_asked():
    from lerobot_robot_so101_target import SO101Target
    robot = SO101Target.__new__(SO101Target)            # no hardware: only the picture patch
    robot._patch, robot._patch_on = None, False
    live = np.zeros((48, 64, 3), np.uint8)
    live[10:20, 5:15] = 200                             # a "pill" in the bin area
    ref = np.full((48, 64, 3), 7, np.uint8)             # the empty table
    robot.set_patch("camera1", [[4, 8, 16, 22]], ref)
    obs = {"camera1": live, "camera2": live}
    robot.show_empty_bins(False)
    assert robot._patch_on is False
    robot.show_empty_bins(True)
    robot._apply_patch(obs)
    assert (obs["camera1"][8:22, 4:16] == 7).all()        # the bin area is the empty table now
    assert obs["camera1"][30, 40].sum() == 0              # the rest of the picture is unchanged
    assert obs["camera2"] is live and (live[10:20, 5:15] == 200).all()   # the original is not touched


def test_runtime_switches_the_patch_off_when_the_arm_leaves_rest():
    from robot.body.arm_phases import PhaseConfig, PhaseTracker
    from robot.body.runtime import VLARuntime
    from robot.config import load_config

    class Robot:
        on = None

        def show_empty_bins(self, on):
            Robot.on = on
    rt = VLARuntime(load_config(), mock=True)
    rt.robot, rt.bin_patch = Robot(), True
    rt._tracker = PhaseTracker(PhaseConfig(), rest_joints=[0, 0, 0, 0, 0], rest_gripper=2.6)
    obs = {f"{j}.pos": 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
    obs["gripper.pos"] = 2.6
    rt.robot._patch_on = True
    rt._on_observation(obs, 0.0)
    assert Robot.on is None                              # still at rest: the patch stays on
    obs["shoulder_lift.pos"] = 60.0                       # the arm goes out to the board (REACH)
    for t in range(10):
        rt._on_observation(obs, 0.1 * t + 0.1)
    assert Robot.on is None                              # 3 Dec: still hidden while it reaches
    rt._tracker.phase = "RELEASE"                         # the pill is let go over the bin
    rt._on_observation(obs, 2.0)
    assert Robot.on is False


# ==================================================== 2. "which one?" answers ===
SCENE = ["", "red", "red", "blue"]                       # top right + bottom left red, bottom right blue


def test_your_choice_completes_the_whole_request():
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 1), ("bottom right", 1))], choose_for_me=False)
    agent.handle("Put one red pill and one blue pill in bin 1.")
    assert not arm.moves and "Which one" in voice.lines[-1]
    agent.handle("Your choice.")                          # no second LLM answer is needed
    assert sorted(arm.moves) == [("blue", "bottom right", 1), ("red", "top right", 1)]
    agent.close()


def test_named_hole_completes_the_whole_request():
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 1), ("bottom right", 1))], choose_for_me=False)
    agent.handle("Put one red pill and one blue pill in bin 1.")
    agent.handle("Bottom left.")                          # 3 Dec: only the red one was moved
    assert sorted(arm.moves) == [("blue", "bottom right", 1), ("red", "bottom left", 1)]
    agent.close()


def test_split_answer_swaps_the_bins():
    agent, arm, voice, eyes, llm = make(["", "blue", "blue", ""], [plan(("top right", 1), ("bottom left", 2))], choose_for_me=False)
    agent.handle("one blue pill in bin 1 and one blue pill in bin 2")
    assert "bin 1" in voice.lines[-1] and not arm.moves
    agent.handle("the bottom left one goes to bin 1")
    assert sorted(arm.moves) == [("blue", "bottom left", 1), ("blue", "top right", 2)]
    agent.close()


def test_a_new_request_instead_of_an_answer_goes_to_the_llm():
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 1), ("bottom right", 1)),
                                                plan(("bottom right", 2))], choose_for_me=False)
    agent.handle("Put one red pill and one blue pill in bin 1.")
    agent.handle("No, just put the blue pill in bin 2.")
    assert arm.moves == [("blue", "bottom right", 2)]
    agent.close()


def test_whisper_variants_of_you_decide():
    from robot.brain.planner import delegates
    for t in ("Your choice.", "Here's your choice.", "That's your choice.", "You decide.", "Up to you.",
              "Any of them.", "Whatever.", "You pick."):
        assert delegates(t), t
    assert not delegates("put the red pill in bin 2")


# ================================================ 3. "I do not see" a pill that is there ===
def test_denying_a_pill_that_is_there_is_repaired():
    agent, arm, voice, eyes, llm = make(SCENE, [reply("chat", "I do not see a blue pill. I see two red pills."),
                                                plan(("bottom right", 1))], choose_for_me=False)
    agent.handle("Put the blue pill in bin 1.")
    assert arm.moves == [("blue", "bottom right", 1)]
    assert not any("do not see a blue" in line for line in voice.lines)
    agent.close()


# ==================================================== 4. continue after a stop ===
def test_continue_after_stop_and_go_home_brings_the_task_back():
    agent, arm, voice, eyes, llm = make(["blue", "", "", "blue"], [plan(("top left", 2), ("bottom right", 2))],
                                        sync=False, move_s=2.0)
    agent.handle("Pick all the blue pills and put them in bin 2.")
    assert wait_for(lambda: arm.busy(), 3)
    agent.stop_now("Stop.")
    assert wait_for(lambda: not agent.hands.busy(), 5)
    agent.quick("resume", "Then continue.")                   # arm still stopped: go home first
    assert "go home first" in voice.lines[-1]
    agent.hands.go_home()
    agent.quick("resume", "Then continue the action.")
    # the stopped pick (top left, still in its hole) is done again, then the waiting one
    assert wait_for(lambda: ("blue", "bottom right", 2) in arm.moves, 12)
    assert arm.moves.count(("blue", "top left", 2)) == 2
    agent.close()


def test_answer_is_built_from_the_counts_said_not_from_a_wrong_llm_plan():
    """Sim replay 3 Dec: the LLM planned TWO red pills for 'one red and one blue'; 'Bottom left.'
    then moved both red ones."""
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 2), ("bottom left", 2))], choose_for_me=False)
    agent.handle("Put one red pill and one blue pill in bin 2.")
    assert not arm.moves and "Which one" in voice.lines[-1]
    agent.handle("Bottom left.")
    assert sorted(arm.moves) == [("blue", "bottom right", 2), ("red", "bottom left", 2)]
    agent.close()


def test_other_red_and_other_blue_are_counted():
    from robot.brain.planner import said_counts
    assert said_counts("I want one red and one blue in bin 1 and other red and other blue in bin 2.") == \
        {"red": 2, "blue": 2}
    assert said_counts("one blue pill in bin 1 and another blue in bin 2") == {"blue": 2}


def test_continue_the_action_is_fixed_code_after_a_stop():
    agent, arm, voice, eyes, llm = make(["blue", "", "", "blue"], [plan(("top left", 1), ("bottom right", 1))],
                                        sync=False, move_s=2.0)
    agent.handle("Put all the blue pills in bin 1.")
    assert wait_for(lambda: arm.busy(), 3)
    agent.stop_now("STOP button")
    assert wait_for(lambda: not agent.hands.busy(), 5)
    agent.hands.go_home()
    agent.handle("Then continue the action.")                 # no LLM answer left: fixed code must do it
    assert wait_for(lambda: ("blue", "bottom right", 1) in arm.moves, 12)
    agent.close()


def test_split_request_you_decide_moves_all_four():
    """'One red and one blue in bin 1 and other red and other blue in bin 2' -> which? -> 'You decide.'
    Sim replay 3 Dec: only the two red pills were moved (the LLM's plan had left out the blue ones)."""
    agent, arm, voice, eyes, llm = make(["red", "blue", "red", "blue"], [plan(("top left", 1), ("bottom left", 2))], choose_for_me=False)
    agent.handle("I want one red and one blue in bin 1 and other red and other blue in bin 2.")
    assert not arm.moves
    agent.handle("You decide.")
    got = sorted((c, b) for c, h, b in arm.moves)
    assert got == [("blue", 1), ("blue", 2), ("red", 1), ("red", 2)]
    agent.close()


# ================================================= 5. 3 Dec afternoon: half of a combined task ===
def test_plugin_hides_only_the_pill_discs():
    from lerobot_robot_so101_target import SO101Target
    robot = SO101Target.__new__(SO101Target)
    robot._patch, robot._patch_on = None, False
    live = np.full((48, 64, 3), 100, np.uint8)
    ref = np.full((48, 64, 3), 7, np.uint8)
    robot.set_patch("camera1", [[0, 0, 30, 30]], ref)
    robot.set_patch_discs([(10, 10, 3)])
    robot.show_empty_bins(True)                           # rest / reach / grasp: the whole boxes
    obs = {"camera1": live}
    robot._apply_patch(obs)
    assert obs["camera1"][25, 25, 0] == 7
    robot.show_empty_bins(True, discs_only=True)          # carrying: only the pill discs
    obs = {"camera1": live}
    robot._apply_patch(obs)
    assert obs["camera1"][10, 10, 0] == 7                 # the pill disc is the empty bin now
    assert obs["camera1"][25, 25, 0] == 100               # the rest of the bin box (the arm) stays


def test_a_missed_pill_does_not_drop_the_rest_and_is_tried_again_at_the_end():
    from robot.body.sim import SimArm
    agent, arm, voice, eyes, llm = make(["red", "blue", "red", ""],
                                        [plan(("top left", 1), ("top right", 1), ("bottom left", 2))])
    arm.fail_holes = {"top left": 2}                      # the first 2 tries of top left miss
    real = arm.move

    def move(color, hole, bin_):
        if arm.fail_holes.get(hole, 0) > 0:
            arm.fail_holes[hole] -= 1
            arm.moves.append((color, hole, bin_))
            return 0                                      # the arm ran, the pill is still there
        return real(color, hole, bin_)
    arm.move = move
    agent.handle("put the red pills and the blue pill away: top left and top right to bin 1, bottom left to bin 2")
    said = " ".join(voice.lines)
    assert "I go on with the others and try it again at the end." in said
    assert arm.moves[-1] == ("red", "top left", 1)        # tried again at the end - and done
    assert voice.lines[-1] == "All done."
    agent.close()


def test_shall_i_try_again_yes_tries_again():
    agent, arm, voice, eyes, llm = make(["red", "", "", ""], [plan(("top left", 1))])
    real = arm.move
    fails = {"n": 4}

    def move(color, hole, bin_):
        if fails["n"] > 0:
            fails["n"] -= 1
            arm.moves.append((color, hole, bin_))
            return 0                                      # the arm ran, the pill is still there
        return real(color, hole, bin_)
    arm.move = move
    agent.handle("put the red pill in bin 1")
    assert voice.lines[-1].endswith("Shall I try again?")
    agent.handle("Yes, try again.")
    assert "Done." in voice.lines
    agent.close()


# ===================================================== 6. intuitive: propose instead of "which bin?" ===
def test_sort_by_colour_is_proposed_and_yes_runs_it():
    agent, arm, voice, eyes, llm = make(["red", "blue", "red", "blue"],
                                        [reply("ask", "Into which bins should I sort them?")])
    agent.handle("Sort the pills by colour.")
    assert voice.lines[-1] == "Shall I put the two red pills in bin 1 and the two blue pills in bin 2?"
    assert not arm.moves
    agent.handle("Yes.")
    assert sorted((c, b) for c, h, b in arm.moves) == [("blue", 2), ("blue", 2), ("red", 1), ("red", 1)]
    agent.close()


def test_clean_up_is_proposed_into_bin_1_and_no_does_nothing():
    agent, arm, voice, eyes, llm = make(["red", "", "blue", ""], [reply("ask", "Which bin should I use?")])
    agent.handle("Clean up the holder.")
    assert voice.lines[-1] == "Shall I put the red pill in bin 1 and the blue pill in bin 1?"
    agent.handle("No.")
    assert not arm.moves
    agent.close()


def test_llm_choosing_a_bin_itself_becomes_a_proposal():
    agent, arm, voice, eyes, llm = make(["red", "blue", "", ""], [plan(("top left", 1), ("top right", 2))])
    agent.handle("Put the pills away.")
    assert voice.lines[-1] == "Shall I put the red pill in bin 1 and the blue pill in bin 2?"
    assert not arm.moves
    agent.close()


def test_tidy_up_proposes_every_pill_even_if_the_llm_left_some_out():
    agent, arm, voice, eyes, llm = make(["red", "blue", "red", "blue"], [plan(("top left", 1), ("bottom left", 1))])
    agent.handle("Can you tidy up the holder?")
    assert voice.lines[-1] == "Shall I put the two red pills in bin 1 and the two blue pills in bin 1?"
    agent.close()


def test_sure_with_nothing_open_is_just_acknowledged():
    agent, arm, voice, eyes, llm = make(["red", "", "", ""], [])
    agent.handle("Sure.")
    assert voice.lines == ["Okay."] and not arm.moves and not llm.users
    agent.close()


# ======================================== 7 Dec: equal pills - the robot chooses itself ===
def test_one_red_and_one_blue_runs_at_once():
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 1), ("bottom right", 1))])
    agent.handle("Put one red pill and one blue pill in bin 1.")
    assert sorted(arm.moves) == [("blue", "bottom right", 1), ("red", "top right", 1)]
    assert voice.lines[0] == "Okay. Two pills: the red and the blue one into bin 1."
    agent.close()


def test_one_red_with_two_red_takes_one_and_says_which():
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 2), ("bottom left", 2))])
    agent.handle("Put one red pill in bin 2.")
    assert len(arm.moves) == 1 and arm.moves[0][0] == "red" and arm.moves[0][2] == 2
    assert voice.lines[0].startswith("Okay. I'll take the red one from the ")
    agent.close()


def test_split_request_runs_all_four_without_a_question():
    agent, arm, voice, eyes, llm = make(["red", "blue", "red", "blue"], [plan(("top left", 1), ("bottom left", 2))])
    agent.handle("I want one red and one blue in bin 1 and other red and other blue in bin 2.")
    got = sorted((c, b) for c, h, b in arm.moves)
    assert got == [("blue", 1), ("blue", 2), ("red", 1), ("red", 2)]
    agent.close()


def test_a_pill_with_no_colour_said_and_different_colours_is_still_asked():
    agent, arm, voice, eyes, llm = make(SCENE, [plan(("top right", 1))])
    agent.handle("put the pill in bin 1")
    assert not arm.moves and voice.lines[-1].startswith("Which")
    agent.close()


def test_llm_asking_which_about_equal_pills_is_answered_by_the_robot():
    """eval case 31: the LLM still asked "which one?" for "put the red pill in bin 1"."""
    agent, arm, voice, eyes, llm = make(["red", "", "red", "blue"],
                                        [reply("ask", "I see two red pills. Which one?")])
    agent.handle("put the red pill in bin 1")
    assert len(arm.moves) == 1 and arm.moves[0][0] == "red" and arm.moves[0][2] == 1
    assert not any("Which one" in line for line in voice.lines)
    agent.close()
