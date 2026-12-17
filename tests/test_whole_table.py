"""Pills outside the holder (2 Dec): the robot sees pills in the bins and anywhere on the table.

The arm only picks from the holes; these pills are seen, named, drawn and announced, never picked.
Simulated table (a drawn camera picture) and recorded camera pictures: no camera, arm or GPU needed.
"""
from pathlib import Path

import numpy as np

from robot.config import load_config
from robot.senses.live import Announcer, LivePerception, describe_spot_change
from robot.senses.perception import Eyes, Scene, Spot, spots_words
from tests.test_live import Clock, Mouth, setup
from tests.test_robot_test_2dec import sim_app  # noqa: F401  (pytest fixture)

ROOT = Path(__file__).resolve().parents[1]


def test_finds_pills_in_the_bins_and_on_the_table():
    cfg, table, eyes = setup({"top left": "red", "bottom right": "blue"})
    table.to_bin("blue", 1)
    table.to_bin("blue", 1)
    table.to_bin("red", 2)
    table.drop("green")
    spots = eyes.find_spots(table.render())
    got = sorted((s.where, s.color) for s in spots)
    assert got == [("bin 1", "blue"), ("bin 1", "blue"), ("bin 2", "red"), ("table", "green")]
    # the pills in the holes are NOT counted again as loose pills
    assert not [s for s in spots if s.where == "table" and s.color in ("red", "blue")]


def test_scene_words_and_describe():
    sc = Scene(spots=[Spot("bin 1", "blue", 0, 0), Spot("bin 1", "blue", 5, 5),
                      Spot("table", "red", 9, 9, near="the holder")], spots_known=True)
    assert spots_words(sc.spots) == ["2 blue pills in bin 1", "a red pill on the table near the holder"]
    assert sc.describe() == ("The pill holder is empty. Outside the holder I see 2 blue pills in bin 1 "
                             "and a red pill on the table near the holder.")
    assert len(sc.in_bin(1, "blue")) == 2 and len(sc.loose("red")) == 1 and not sc.in_bin(2)


def test_live_scene_has_the_bins_and_events_for_hand_changes():
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(5)
    assert live.scene(timeout=0).spots == [] and live.scene(timeout=0).spots_known
    table.to_bin("blue", 1)                               # someone puts a blue pill into bin 1
    c.run(6)
    sc = live.scene(timeout=0)
    assert [(s.where, s.color) for s in sc.spots] == [("bin 1", "blue")]
    assert [(e.kind, e.hole, e.color) for e in c.events] == [("seen", "bin 1", "blue")]
    assert c.events[0].text() == "blue pill seen in bin 1"


def test_one_odd_picture_does_not_add_or_remove_a_pill():
    cfg, table, eyes = setup({"top left": "red"})
    table.to_bin("blue", 2)
    live = LivePerception(eyes, table, cfg)
    c = Clock(live, table).run(6)
    odd = table.reference()                               # one picture without the pill
    c.run(1, picture=odd)
    c.run(1)
    assert [(s.where, s.color) for s in live.scene(timeout=0).spots] == [("bin 2", "blue")]
    assert c.events == []


def test_robot_move_into_a_bin_is_seen_but_not_announced():
    cfg, table, eyes = setup({"top left": "red", "top right": "blue"})
    busy = {"on": False}
    live = LivePerception(eyes, table, cfg, busy=lambda: busy["on"])
    mouth = Mouth()
    ann = Announcer(cfg, live, mouth)
    c = Clock(live, table, ann).run(6)
    busy["on"] = True                                     # the arm moves the red pill to bin 2
    table.take("top left")
    table.to_bin("red", 2)
    c.run(5)
    busy["on"] = False
    c.run(20)
    assert mouth.lines == []
    assert [(s.where, s.color) for s in live.scene(timeout=0).spots] == [("bin 2", "red")]


def test_announces_a_pill_put_on_the_table_by_hand():
    cfg, table, eyes = setup({"top left": "red"})
    cfg["live"].update(announce_gone=True, announce_gap_s=0)     # the "gone" sentences on (off by default)
    live = LivePerception(eyes, table, cfg)
    mouth = Mouth()
    ann = Announcer(cfg, live, mouth)
    c = Clock(live, table, ann).run(6)
    table.drop("green")
    c.run(15)
    assert len(mouth.lines) == 1
    assert mouth.lines[0].startswith("I can see a green pill on the table")
    assert mouth.lines[0].endswith("now.")
    table.clear_outside()
    c.run(15)
    assert mouth.lines[1].startswith("The green pill on the table") and mouth.lines[1].endswith("is gone.")


def test_by_default_pills_taken_away_are_not_announced():
    """7 Dec: hands moving pills around made it talk every second ("... is gone", "bin 2 is empty now")."""
    cfg, table, eyes = setup({"top left": "red"})
    live = LivePerception(eyes, table, cfg)
    mouth = Mouth()
    ann = Announcer(cfg, live, mouth)
    c = Clock(live, table, ann).run(6)
    table.drop("green")
    c.run(40)
    assert len(mouth.lines) == 1
    table.clear_outside()
    c.run(120)
    assert len(mouth.lines) == 1


def test_pill_already_on_the_table_at_the_start_is_not_news():
    cfg, table, eyes = setup({"top left": "red"})
    table.drop("blue")
    live = LivePerception(eyes, table, cfg)
    mouth = Mouth()
    ann = Announcer(cfg, live, mouth)
    c = Clock(live, table, ann).run(10)
    table.put("green", "top right")                       # an unrelated change
    c.run(15)
    assert mouth.lines == ["I can see a green pill in the top right hole now."]


def test_describe_spot_change_sentences():
    assert describe_spot_change({}, {("bin 1", "blue"): 1}) == "I can see a blue pill in bin 1 now."
    assert describe_spot_change({("bin 1", "blue"): 1}, {}) == "Bin 1 is empty now."
    assert describe_spot_change({("bin 1", "blue"): 2}, {("bin 1", "blue"): 1}) == \
        "The blue pill in bin 1 is gone."
    assert describe_spot_change({}, {("table", "red"): 2}, {("table", "red"): "on the table near bin 2"}) == \
        "I can see 2 red pills on the table near bin 2 now."


def test_bin_check_counts_pills_in_the_bin():
    cfg, table, _ = setup({"top left": "red"})
    eyes = Eyes(cfg, frame_source=table.render, scene_map=table.scene_map(cfg), reference=table.reference())
    before = eyes.look(use_vlm=False, save_as="")
    table.take("top left")
    table.to_bin("red", 1)
    after = eyes.look(use_vlm=False, save_as="")
    assert eyes.bin_gained(before, after, 1, "red") is True
    assert eyes.bin_gained(before, after, 2, "red") in (False, None)


def test_recorded_pictures_no_false_pills():
    """The real camera (24 Nov, arm at rest, 4 pills in the holder): nothing outside the holder."""
    import cv2
    cfg = load_config()
    eyes = Eyes(cfg)
    frames = np.load(ROOT / "data" / "mock_frames.npz")["camera1"]
    live = LivePerception(eyes, None, cfg)
    for i in range(12):
        live.step(cv2.cvtColor(frames[i * 20], cv2.COLOR_RGB2BGR), i * 0.1)
    assert live.scene(timeout=0).spots == []
    empty = cv2.imread(str(ROOT / "data" / "scene_empty.png"))
    assert eyes.find_spots(empty) == []


def test_recorded_picture_with_pills_outside_the_holder():
    """Real pill pictures (cut from the camera) laid into bin 1 and onto the table."""
    import cv2
    cfg = load_config()
    eyes = Eyes(cfg)
    src = cv2.cvtColor(np.load(ROOT / "data" / "mock_frames.npz")["camera1"][239], cv2.COLOR_RGB2BGR)
    img = cv2.imread(str(ROOT / "data" / "scene_empty.png"))
    blue, red = src[226:245, 433:453], src[173:193, 425:445]

    def paste(p, x, y):
        mk = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[..., 1] > 90
        img[y:y + p.shape[0], x:x + p.shape[1]][mk] = p[mk]
    paste(blue, 150, 255)          # bin 1
    paste(red, 300, 330)           # the open table
    got = sorted((s.where, s.color) for s in eyes.find_spots(img))
    assert got == [("bin 1", "blue"), ("table", "red")]


def test_search_area_can_be_switched():
    cfg, table, eyes = setup({"top left": "red"})
    cfg["perception"]["whole_table"] = False
    table.to_bin("blue", 1)
    assert Eyes(cfg, scene_map=table.scene_map(cfg), reference=table.reference()).find_spots(table.render()) == []


# ============================================================ the brain ===
def test_planner_knows_pills_outside_and_never_plans_them():
    from robot.brain.planner import check_plan, normalise_plan, user_message
    from tests.test_agent import HOLES, plan, view
    v = view(dict(zip(HOLES, ["red", "", "", ""])),
             outside=[{"color": "blue", "place": "in bin 1"}, {"color": "green", "place": "on the table near the holder"}])
    msg = user_message(v, "put the green pill in bin 2")
    assert "outside the holder (seen; the arm cannot pick these, it learned only the holes): a blue pill in bin 1, a green pill on the table near the holder." in msg
    probs = check_plan(normalise_plan(plan(("top left", 2)), HOLES), v, "put the green pill in bin 2")
    assert [p.kind for p in probs] == ["outside"]
    assert probs[0].say.startswith("The green one is on the table near the holder. I can't pick it up there yet")
    # a colour that IS in the holder: no problem from the pills outside
    assert check_plan(normalise_plan(plan(("top left", 2)), HOLES), v, "put the red pill in bin 2") == []
    # nothing outside: the line is not in the prompt at all (same prompt as before 2 Dec)
    assert "outside the holder" not in user_message(view(dict(zip(HOLES, ["red", "", "", ""]))), "hi")


def test_agent_answers_outside_pill_with_the_llm_plan():
    from robot.brain.agent import Agent
    from robot.body.sim import SimArm, SimEyes
    from tests.test_agent import FakeLLM, HOLES, Lines, plan
    cfg = load_config()
    eyes = SimEyes(dict(zip(HOLES, ["red", "", "", ""])))
    real_look = eyes.look

    def look(*a, **k):                       # the sim eyes + one blue pill lying in bin 1
        sc = real_look(*a, **k)
        sc.spots, sc.spots_known = [Spot("bin 1", "blue", 0, 0)], True
        return sc
    eyes.look = look
    arm = SimArm(eyes)
    voice = Lines(arm)
    cfg["agent"]["understanding"] = "legacy"
    agent = Agent(cfg, eyes, arm, voice, FakeLLM([plan(("top left", 2))]), sync=True)
    agent.handle("put the blue pill in bin 2")
    assert arm.moves == []
    said = " ".join(voice.lines)
    assert "The blue one is in bin 1. I can't pick it up there yet" in said


# ================================================================ app ===
def test_app_sees_a_pill_dropped_on_the_table_and_explains(sim_app):
    from tests.test_agent import wait_for
    app = sim_app
    assert app.load()
    assert "lies on the table" in app.sim_table("!drop yellow")
    assert wait_for(lambda: [x["color"] for x in app.state()["table"]["loose"]] == ["yellow"], 8)
    assert app.state()["table"]["loose"][0]["place"].replace("lying ", "").startswith("on the table")
    st = app.state()
    assert any(s["where"] == "table" and s["color"] == "yellow" for s in st["table"]["spots"])
    assert app.layout()["area"] == [] or len(app.layout()["area"]) >= 3
    app.say("put the yellow pill in bin 1")
    assert wait_for(lambda: any(i["who"] == "robot" and "pick it up there yet" in i["text"]
                                for i in app.feed.since(0)), 8)
    app.close()


# ============================================================= models ===
def _fake_model(root, run, step, ptype, dataset):
    import json
    d = root / run / "checkpoints" / step / "pretrained_model"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"type": ptype}), encoding="utf-8")
    (d / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "me/" + dataset}}), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"0" * 2048)
    return d


def test_model_list_and_choice(tmp_path):
    from robot.app.robot_app import RobotApp
    from robot.body.models import list_models
    cfg = load_config()
    cfg["training"]["output_dir"] = str(tmp_path)
    cfg["vla"]["models"] = []                    # no curated list: every checkpoint in output_dir
    _fake_model(tmp_path, "smolvla_pills_target_trim2", "020000", "smolvla", "pills_target_trim2")
    _fake_model(tmp_path, "act_pills_target_trim2", "010000", "act", "pills_target_trim2")
    _fake_model(tmp_path, "diffusion_pills_target", "020000", "diffusion", "pills_target")
    _fake_model(tmp_path, "smolvla_pills", "020000", "smolvla", "pills")
    cfg["vla"]["policy_path"] = str(tmp_path / "smolvla_pills_target_trim2/checkpoints/020000/pretrained_model")
    ms = {m.run: m for m in list_models(cfg)}
    assert ms["smolvla_pills_target_trim2"].default and ms["smolvla_pills_target_trim2"].inference == "rtc"
    assert ms["act_pills_target_trim2"].inference == "sync" and ms["act_pills_target_trim2"].name == "ACT"
    assert ms["diffusion_pills_target"].usable and not ms["diffusion_pills_target"].trimmed
    assert not ms["smolvla_pills"].usable and "target numbers" in ms["smolvla_pills"].why_not
    app = RobotApp(cfg, voice=False, listen=False)
    assert len(app.state()["models"]) == 4
    assert "cannot be told which hole" in app.choose_model(ms["smolvla_pills"].path)
    assert app.choose_model(ms["act_pills_target_trim2"].path) == ""
    assert cfg["vla"]["policy_path"] == ms["act_pills_target_trim2"].path
    assert app.choose_model(ms["diffusion_pills_target"].path) == ""
    assert cfg["runtime"]["stall_leave_s"] == 20           # untrimmed data: it waits at rest first


def test_the_app_offers_only_the_models_listed_in_config(tmp_path):
    """17 Dec: one checkpoint per trained model, in the order of vla.models - not every checkpoint."""
    from robot.body.models import list_models
    cfg = load_config()
    cfg["training"]["output_dir"] = str(tmp_path)
    act = _fake_model(tmp_path, "act_pills_target_trim2", "020000", "act", "pills_target_trim2")
    _fake_model(tmp_path, "act_pills_target_trim2", "010000", "act", "pills_target_trim2")   # not listed
    jepa = _fake_model(tmp_path, "vla_jepa_seed1000", "060000", "vla_jepa", "pills_target_trim2")
    cfg["vla"]["models"] = [str(act), {"path": str(jepa), "label": "VLA-JEPA - step 60000"},
                            {"path": str(tmp_path / "missing"), "label": "pi0.5 - not trained yet"}]
    cfg["vla"]["policy_path"] = str(act)
    ms = list_models(cfg)
    assert [m.name for m in ms] == ["ACT", "VLA-JEPA", "pi0.5"]
    assert ms[0].default and ms[0].step == "020000" and ms[1].label == "VLA-JEPA - step 60000"
    assert ms[1].language and ms[1].usable
    assert not ms[2].usable and "not found" in ms[2].why_not


def test_after_that_adds_to_the_waiting_steps_and_unchecked_finds_are_not_pills():
    from robot.brain.reasoner import appends_to_queue, careful_question
    assert appends_to_queue("and after that the green one to bin 1")
    assert not appends_to_queue("no wait, the blue one should go to bin 1 instead")
    assert not appends_to_queue("do the red one first")
    assert careful_question("which colour has the most pills?")
    assert not careful_question("put the red pill in bin 1")

    from types import SimpleNamespace
    from robot.senses.scene_vlm import SceneReader
    r = SceneReader.__new__(SceneReader)
    r.check_with_vlm, r.vlm, r._cache = True, object(), {}
    r.eyes = SimpleNamespace(vlm_ok=lambda: True)
    sp = SimpleNamespace(x=100, y=50, color="red")
    assert not r.confirmed(sp) and not r.rejected(sp)       # not checked yet
    r._cache[(100 // 12, 50 // 12, "red")] = "screw"
    assert r.rejected(sp) and not r.confirmed(sp)
