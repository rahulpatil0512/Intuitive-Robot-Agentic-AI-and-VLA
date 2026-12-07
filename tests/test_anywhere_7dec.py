"""7 Dec: pick from ANYWHERE - point targets (where the pill is) instead of hole numbers.

* robot/body/target.py: the encoding; the plugin sends it for 'spot:x,y[,angle]' and for hole names
* robot/tools/point_dataset.py: the picked pill of a recording is found from its first/last picture
* the agent plans a pill lying on the table when the arm's model can pick anywhere
No arm, camera, GPU or Ollama.
"""
import pytest

from robot.body.target import parse_spot, point_names, point_vector, spot_label
from tests.test_live import setup


def test_point_vector_and_labels():
    assert point_names(2) == ["target_x.pos", "target_y.pos", "target_lie_c.pos", "target_lie_s.pos",
                              "target_bin_1.pos", "target_bin_2.pos"]
    assert point_vector(320, 240, None, 2, 2) == [0.5, 0.5, 0.0, 0.0, 0.0, 1.0]
    v = point_vector(64, 48, 90, 1, 2)                       # lying across: cos(180) = -1
    assert v[:4] == [0.1, 0.1, -1.0, 0.0] and v[4:] == [1.0, 0.0]
    assert point_vector(0, 0, 0, 1, 2)[2:4] == point_vector(0, 0, 180, 1, 2)[2:4]   # a capsule turned 180 deg
    assert spot_label(310, 255, 34.6) == "spot:310,255,35" and parse_spot("spot:310,255,35") == (310, 255, 35.0)
    assert parse_spot("spot:10,20") == (10, 20, None) and parse_spot("top left") is None
    with pytest.raises(ValueError):
        point_vector(1, 1, None, 3, 2)


def test_plugin_point_mode_sends_where_the_pill_is():
    from lerobot_robot_so101_target import SO101Target, SO101TargetConfig, target_names
    cfg = SO101TargetConfig(port="X", id="t", target_mode="point", hole_points={"top left": [485, 236]})
    robot = SO101Target.__new__(SO101Target)
    import threading
    robot.config, robot._target_lock = cfg, threading.Lock()
    robot.target_mode = "point"
    robot._target_names = target_names(list(cfg.holes), 2, "point")
    got = robot.set_target("spot:320,240,90", 2)
    assert list(got.values()) == [0.5, 0.5, -1.0, 0.0, 0.0, 1.0]
    got = robot.set_target("top left", 1)                    # a hole still works: its centre, standing
    assert list(got.values()) == [0.7578, 0.4917, 0.0, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        robot.set_target("middle", 1)


def test_the_picked_pill_is_found_from_the_first_and_last_picture():
    from robot.tools.point_dataset import find_picked
    cfg, table, eyes = setup({"top left": "red"})
    table.drop("blue")
    first = table.render()
    table.loose.clear()                                      # the blue pill was picked
    p = find_picked(eyes, first, table.render())
    assert p is not None and p["color"] == "blue" and p["hole"] == "" and p["where"].startswith("on the table")
    table.take("top left")                                   # a hole recording
    cfg, table, eyes = setup({"bottom right": "green"})
    first = table.render()
    table.take("bottom right")
    p = find_picked(eyes, first, table.render())
    assert p["hole"] == "bottom right"


def test_recording_plan_varies_place_and_bin():
    from robot.tools.point_dataset import recording_plan
    plan = recording_plan(16, 2)
    assert [r["bin"] for r in plan[:4]] == [1, 2, 1, 2]
    assert len({r["place"] for r in plan}) >= 6


def test_agent_picks_a_pill_on_the_table_when_the_model_can():
    from robot.senses.scene_vlm import SceneReading, Thing
    from tests.test_agent import make, plan
    agent, arm, voice, eyes, llm = make(["red", "", "", ""], [plan(("top left", 2))])
    arm.picks_anywhere = True
    agent.scene_reader = type("R", (), {})()
    agent.scene_reader.latest = SceneReading(things=[
        Thing("red", "hole", hole="top left", where="in the top left hole"),
        Thing("blue", "table", pose="lying", where="on the table near bin 2", x=300, y=300, angle=40.0)],
        t=__import__("time").time())
    eyes.look_spots = None
    real = eyes.look

    def look(*a, **k):
        from robot.senses.perception import Spot
        sc = real(*a, **k)
        sc.spots, sc.spots_known = [Spot("table", "blue", 300, 300, near="bin 2", elong=2.5, angle=40.0)], True
        return sc
    eyes.look = look
    agent._view_area = None
    agent.handle("put the blue pill in bin 1")
    assert arm.moves and arm.moves[0][1] == "spot:300,300,40" and arm.moves[0][2] == 1
    assert voice.lines[0] == "Okay. I'll take the blue one lying on the table near bin 2, into bin 1." or \
        voice.lines[0].startswith("Okay. I'll take the blue one")
    agent.close()


def test_without_an_anywhere_model_the_robot_explains():
    from robot.senses.perception import Spot
    from tests.test_agent import make, plan
    agent, arm, voice, eyes, llm = make(["red", "", "", ""], [plan(("top left", 2))])
    real = eyes.look

    def look(*a, **k):
        sc = real(*a, **k)
        sc.spots, sc.spots_known = [Spot("table", "blue", 300, 300, near="bin 2")], True
        return sc
    eyes.look = look
    agent.handle("put the blue pill in bin 1")
    assert not arm.moves and "I can't pick it up there yet" in voice.lines[-1]
    agent.close()
