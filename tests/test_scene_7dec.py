"""7 Dec: the robot understands the whole scene, talks like a person, and its policy sees only its target.

* robot/senses/scene_vlm.py: OpenCV finds every pill (with place and pose), the VLM checks each find
  once from a close-up ("pill, or a cable?"); the result is what the robot says and knows.
* the plugin hides the OTHER pills from the policy (it was trained with one pill on the table).
Simulated table and a fake VLM: no camera, arm, GPU or Ollama.
"""
import numpy as np

from robot.senses.perception import Scene, Spot, _elongation
from robot.senses.scene_vlm import SceneReader, SceneReading, Thing, _is_pill, counted, describe, reading_from_scene
from tests.test_live import setup


class FakeVLM:
    enabled = True

    def __init__(self, answer="red capsule pill"):
        self.answer, self.asked = answer, 0

    def chat_json(self, system, user, images=None, history=None):
        self.asked += 1
        return {"object": self.answer}


# ================================================================ pose / place ===
def test_elongation_tells_lying_from_standing():
    m = np.zeros((40, 40), bool)
    m[15:25, 15:25] = True                          # round-ish blob seen end-on: standing
    assert _elongation(m)[0] < 1.25
    m = np.zeros((40, 40), bool)
    m[17:23, 5:35] = True                           # a capsule on its side: long
    el, ang = _elongation(m)
    assert el > 2.0 and abs(ang) < 10
    assert Spot("table", "red", 0, 0, elong=2.4).pose == "lying"
    assert Spot("table", "red", 0, 0, elong=1.1).pose == "standing"
    assert Spot("table", "red", 0, 0, elong=1.5).pose == "unsure"


def test_place_words_for_the_new_places():
    assert Spot("table", "red", 0, 0, detail="holder top").place() == "on top of the holder"
    assert Spot("bin 2", "red", 0, 0, detail="bin edge", near="bin 2").place() == "on the edge of bin 2"
    assert Spot("table", "red", 0, 0, detail="floor").place() == "on the floor"


# ================================================================ the reading ===
def test_reading_merges_holes_and_spots_and_drops_what_the_vlm_rejects():
    sc = Scene(spots=[Spot("bin 1", "blue", 10, 10, elong=2.5), Spot("table", "red", 50, 50, near="bin 2")],
               spots_known=True)
    sc.spots[1].checked = "cable"
    r = reading_from_scene(sc)
    assert [(t.color, t.on, t.pose) for t in r.things] == [("blue", "bin 1", "lying")]
    assert _is_pill("red capsule pill") and _is_pill("a blue tablet")
    assert not _is_pill("cable") and not _is_pill("nothing") and not _is_pill("shadow on the table")


def test_describe_groups_by_place_and_counts():
    r = SceneReading(things=[Thing("red", "hole", hole="top left", where="in the top left hole"),
                             Thing("red", "hole", hole="top right", where="in the top right hole"),
                             Thing("blue", "hole", hole="bottom left", where="in the bottom left hole"),
                             Thing("blue", "bin 1", where="in bin 1"), Thing("red", "bin 1", where="in bin 1"),
                             Thing("green", "table", pose="lying", where="on the table near bin 2")])
    assert describe(r) == ("The holder has two red pills and a blue pill. Also a blue and a red pill in bin 1 "
                           "and a green pill lying on the table near bin 2.")
    assert counted([Thing("blue", "bin 1"), Thing("blue", "bin 1"), Thing("red", "bin 1")]) == "two blue pills and a red pill"
    assert describe(SceneReading()) == "I don't see any pills on the table."


def test_scene_reader_on_the_simulated_table_asks_the_vlm_once_per_find():
    cfg, table, eyes = setup({"top left": "red", "bottom right": "blue"})
    table.to_bin("blue", 1)
    table.drop("green")
    vlm = FakeVLM("green capsule pill")
    eyes.vlm = vlm
    reader = SceneReader(cfg, vlm, eyes)
    img = table.render()
    r = reader.read(img)
    assert r.used_vlm and vlm.asked == 2                      # the two finds outside the holes
    got = sorted((t.color, t.on) for t in r.things)
    assert got == [("blue", "bin 1"), ("blue", "hole"), ("green", "table"), ("red", "hole")]
    reader.read(img)
    assert vlm.asked == 2                                     # cached: a still pill is asked about once


def test_scene_reader_drops_a_find_the_vlm_calls_a_cable():
    cfg, table, eyes = setup({"top left": "red"})
    table.drop("green")
    vlm = FakeVLM("a green cable")
    eyes.vlm = vlm
    r = SceneReader(cfg, vlm, eyes).read(table.render())
    assert [(t.color, t.on) for t in r.things] == [("red", "hole")] and r.rejected == 1


# ======================================================= the policy sees one pill ===
def test_plugin_hides_the_other_pills_until_home():
    from lerobot_robot_so101_target import SO101Target
    robot = SO101Target.__new__(SO101Target)
    robot._patch, robot._patch_on = None, False
    ref = np.full((48, 64, 3), 7, np.uint8)
    robot.set_patch("camera1", [[0, 0, 4, 4]], ref)
    live = np.full((48, 64, 3), 100, np.uint8)
    robot.set_patch_others([(30, 30, 3)])
    robot.show_others(True)
    obs = {"camera1": live}
    robot._apply_patch(obs)
    assert obs["camera1"][30, 30, 0] == 7                    # the other pill: empty table
    assert obs["camera1"][2, 2, 0] == 100                    # bins not patched (bin patch is off)
    assert obs["camera1"][10, 50, 0] == 100
    robot.show_others(False)
    assert robot._others_on is False


def test_runtime_turns_the_others_patch_off_when_the_move_is_done():
    from robot.body.arm_phases import PhaseConfig, PhaseTracker
    from robot.body.runtime import VLARuntime
    from robot.config import load_config

    class Robot:
        _patch_on = False
        _others_on = True

        def show_others(self, on):
            Robot._others_on = on

        def show_empty_bins(self, on, discs_only=False):
            pass
    rt = VLARuntime(load_config(), mock=True)
    rt.robot, rt.bin_patch = Robot(), True
    rt._tracker = PhaseTracker(PhaseConfig(), rest_joints=[0, 0, 0, 0, 0], rest_gripper=2.6)
    obs = {f"{j}.pos": 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
    obs["gripper.pos"] = 2.6
    rt._tracker.phase = "RETURN"
    rt._on_observation(obs, 0.0)
    assert Robot._others_on is True                          # still on the way home: hidden
    rt._tracker.phase = "DONE"
    rt._on_observation(obs, 0.1)
    assert Robot._others_on is False


# ================================================================ the talk ===
def test_greeting_says_the_scene_once_and_offers_to_sort():
    from tests.test_agent import make
    agent, arm, voice, eyes, llm = make(["red", "blue", "red", "blue"], [])
    agent.greet()
    assert "Shall I sort them by colour" in voice.lines[-1]
    agent.handle("yes")
    assert sorted((c, b) for c, h, b in arm.moves) == [("blue", 2), ("blue", 2), ("red", 1), ("red", 1)]
    agent.close()


def test_what_can_you_do_is_answered_honestly():
    from tests.test_agent import make
    agent, arm, voice, eyes, llm = make(["red", "", "", ""], [])
    agent.handle("Now, what you can do?")
    assert voice.lines[-1].startswith("I move pills standing in the holder into a bin") and not llm.users
    agent.close()


def test_session_notes_and_told_line_reach_the_llm():
    from tests.test_agent import make, plan, reply
    agent, arm, voice, eyes, llm = make(["red", "blue", "", ""], [plan(("top left", 2)), reply("chat", "Sure.")])
    agent.greet()
    agent.handle("put the red pill in bin 2")
    agent.handle("what did I ask you before?")
    msg = llm.users[-1]
    assert 'asked "put the red pill in bin 2" -> red top left -> bin 2: done' in msg
    assert "already told the person: what is on the table" in msg
    agent.close()
