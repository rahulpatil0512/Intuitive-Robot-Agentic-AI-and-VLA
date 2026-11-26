"""Self-tests. They need no robot, camera, microphone, GPU or Ollama."""
import json
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.agent import Agent, SimArm, SimEyes
from robot.config import load_config
from robot.language import Item, canon_color, combine, parse
from robot.lerobot_cli import Arm, LeRobot, unknown_flags
from robot.llm import Ollama
from robot.plan import PlanStore, make_plan

HOLES = ["top left", "top right", "bottom left", "bottom right"]


# ============================================================ language ====
@pytest.mark.parametrize("text,expected", [
    ("Pick the red pill and put it in bin 2", [("red", 2)]),
    ("pick the read pill, put it in bin to", [("red", 2)]),
    ("put the red and the blue pill in bin 1", [("red", 1), ("blue", 1)]),
    ("red in bin 1 and blue in been two", [("red", 1), ("blue", 2)]),
    ("take the red and the blue pill and put them in bin 2", [("red", 2), ("blue", 2)]),
    ("put the green one in bin 1 and the black one too", [("green", 1), ("black", 1)]),
    ("move the crimson capsule to the second bin", [("red", 2)]),
    ("pick the pill and put it in bin 1", [(None, 1)]),
    ("pick the blue pill", [("blue", None)]),
])
def test_rule_reader(text, expected):
    assert [(i.color, i.bin) for i in parse(text).items] == expected


def test_rule_reader_all_and_except():
    p = parse("put all pills except the black one in bin 2")
    assert p.items[0].all and p.items[0].exclude == ["black"] and p.items[0].bin == 2
    p = parse("move all red pills to bin 1")
    assert p.items[0].all and p.items[0].color == "red"


def test_rule_reader_small_answers():
    assert parse("two").bare == 2 and parse("bin to").bins == [2]
    assert parse("the left one").where == "left" and parse("top right").where == "top right"
    assert parse("both").all_word and parse("yes please").yes and parse("no").no
    assert parse("what do you see?").describe and parse("why did you do that").explain
    assert parse("okay stop now").stop and parse("never mind").cancel
    assert not parse("hello how are you").items
    assert parse("all right").where is None


def test_canon_color():
    assert canon_color("Light Blue") == "blue" and canon_color("gray") == "grey"
    assert canon_color("none") is None and canon_color("lavender") == "lavender"


def llm_out(intent="move", moves=(), reply=""):
    return {"intent": intent, "reply": reply,
            "items": [Item(color=c, bin=b, all=(c is None)) for c, b in moves]}


def test_combine_agree_disagree_and_free_wording():
    ok = combine(parse("put the red pill in bin 2"), llm_out(moves=[("red", 2)]), 2)
    assert ok["intent"] == "move" and ok["items"][0].bin == 2
    assert combine(parse("put the red pill in bin 2"), llm_out(moves=[("blue", 2)]), 2)["intent"] == "say"
    assert combine(parse("put the red pill in bin 2"), llm_out(moves=[("red", 1)]), 2)["intent"] == "say"
    free = combine(parse("the lavender one goes left"), llm_out(moves=[("lavender", 1)]), 2)
    assert free["intent"] == "move" and free["items"][0].color == "lavender"
    assert combine(parse("put red in bin 3"), None, 2)["intent"] == "say"
    assert combine(parse("hello"), llm_out("chat", reply="Hi!"), 2)["reply"] == "Hi!"
    filled = combine(parse("now the blue pill"), llm_out(moves=[("blue", 1)]), 2, last_bin=1)
    assert filled["items"][0].bin == 1          # "same bin" came from the LLM
    # no bin said, nothing moved before: the LLM must not pick a bin
    guess = combine(parse("put green bottom left"), llm_out(moves=[("green", 1)]), 2)
    assert guess["intent"] == "move" and guess["items"][0].bin is None
    guess = combine(parse("now the blue pill"), llm_out(moves=[("blue", 1)]), 2, last_bin=2)
    assert guess["items"][0].bin is None
    same = combine(parse("blue in the same one"), llm_out(moves=[("blue", 2)]), 2, last_bin=2)
    assert same["items"][0].bin == 2


# =============================================================== agent ====
class Mouth:
    def __init__(self):
        self.lines = []

    def say(self, text):
        self.lines.append(text)


class FakeLLM:
    enabled = True

    def __init__(self, answers):
        self.answers = list(answers)
        self.users = []                      # what the planner sent (STATE + sentence)

    def chat_json(self, system, user, images=None, history=None):
        self.users.append(user)
        return self.answers.pop(0) if self.answers else None


def plan(*steps, mode="add", say="Okay."):
    return {"action": "plan", "say": say, "mode": mode,
            "steps": [{"hole": h, "bin": b} for h, b in steps]}


def reply(action, say=""):
    return {"action": action, "say": say, "mode": "add", "steps": []}


def make_agent(layout, llm=None, fail_times=0, uncertain=None, **agent_opts):
    cfg = load_config()
    cfg["agent"].update(agent_opts)
    eyes = SimEyes(dict(zip(HOLES, layout)), uncertain)
    arm = SimArm(eyes, fail_times)
    mouth = Mouth()
    return Agent(cfg, eyes, arm, mouth, llm), arm, mouth, eyes


def test_agent_simple_move():
    agent, arm, mouth, eyes = make_agent(["red", "blue", "green", "black"])
    assert agent.engine == "langgraph"
    assert agent.handle("pick the blue pill and put it in bin 2")
    assert arm.moves == [("blue", "top right", 2)]
    assert "Done. The blue pill is in bin 2." in mouth.lines
    assert eyes.layout["top right"] == ""


def test_agent_asks_for_bin_then_moves():
    agent, arm, mouth, _ = make_agent(["red", "blue", "", ""])
    agent.handle("pick the red pill")
    assert not arm.moves and "which bin" in mouth.lines[-1].lower()
    agent.handle("two")
    assert arm.moves == [("red", "top left", 2)]


def test_agent_colour_not_there_and_empty_holder():
    agent, arm, mouth, _ = make_agent(["red", "", "", ""])
    agent.handle("put the green pill in bin 1")
    assert not arm.moves and "do not see a green pill" in mouth.lines[-1]
    agent, arm, mouth, _ = make_agent(["", "", "", ""])
    agent.handle("put the red pill in bin 1")
    assert not arm.moves and "empty" in mouth.lines[-1]


def test_agent_two_same_colour_asks_which():
    agent, arm, mouth, _ = make_agent(["red", "red", "blue", ""])
    agent.handle("put the red pill in bin 1")
    assert not arm.moves and "Which one" in mouth.lines[-1]
    agent.handle("the right one")
    assert arm.moves == [("red", "top right", 1)]
    agent, arm, mouth, _ = make_agent(["red", "red", "blue", ""])
    agent.handle("put the red pill in bin 1")
    agent.handle("both")
    assert [m[1] for m in arm.moves] == ["top left", "top right"]


def test_agent_no_colour_said():
    agent, arm, mouth, _ = make_agent(["", "", "black", ""])
    agent.handle("pick the pill and put it in bin 1")      # only one pill: obvious
    assert arm.moves == [("black", "bottom left", 1)]
    agent, arm, mouth, _ = make_agent(["red", "blue", "", ""])
    agent.handle("pick the pill and put it in bin 1")
    assert not arm.moves and "Which pill" in mouth.lines[-1]
    agent.handle("the blue one")
    assert arm.moves == [("blue", "top right", 1)]


def test_agent_everything_except():
    agent, arm, _, _ = make_agent(["red", "blue", "green", "black"])
    agent.handle("put all pills except the black one in bin 2")
    assert [m[0] for m in arm.moves] == ["red", "blue", "green"] and all(m[2] == 2 for m in arm.moves)


def test_agent_uncertain_colour_needs_yes():
    agent, arm, mouth, _ = make_agent(["red", "", "", ""], uncertain=["top left"])
    agent.handle("put the red pill in bin 1")
    assert not arm.moves and "not fully sure" in mouth.lines[-1]
    agent.handle("no")
    assert not arm.moves
    agent.handle("put the red pill in bin 1")
    agent.handle("yes")
    assert arm.moves == [("red", "top left", 1)]


def test_agent_retry_then_give_up():
    agent, arm, mouth, _ = make_agent(["red", "", "", ""], fail_times=1)
    agent.handle("put the red pill in bin 1")
    assert len(arm.moves) == 2 and "Done. The red pill is in bin 1." in mouth.lines
    agent, arm, mouth, _ = make_agent(["red", "blue", "", ""], fail_times=5)
    agent.handle("put the red pill and the blue pill in bin 1")
    assert len(arm.moves) == 2 and "could not pick up the red pill" in mouth.lines[-1]


def test_agent_disagreement_never_moves():
    """Phase 4: the LLM plans the BLUE pill for "the red pill": the validator sends it back once,
    the LLM insists, so the robot asks instead of moving."""
    llm = FakeLLM([plan(("top right", 1)), plan(("top right", 1))])
    agent, arm, mouth, _ = make_agent(["red", "blue", "", ""], llm=llm)
    agent.handle("put the red pill in bin 1")
    assert not arm.moves and "not sure" in mouth.lines[-1]
    assert len(llm.users) == 2 and "the pill in the top right hole is blue" in llm.users[1]


def test_agent_llm_free_wording_chat_describe_explain_stop():
    llm = FakeLLM([plan(("top left", 1), ("top right", 1)),
                   reply("chat", "I am fine, thank you."),
                   reply("chat", "The holder is empty now."),
                   reply("chat", "You asked me to tidy up, so I moved both pills to bin 1."),
                   reply("goodbye", "Goodbye!")])
    agent, arm, mouth, _ = make_agent(["red", "blue", "", ""], llm=llm)
    agent.handle("could you tidy up the holder into the first container")
    assert [m[0] for m in arm.moves] == ["red", "blue"]
    assert "I found 2 pills. I will move the red pill to bin 1 and the blue pill to bin 1." in mouth.lines[0]
    agent.handle("how are you")
    assert mouth.lines[-1] == "I am fine, thank you."
    agent.handle("what do you see")
    assert "top left = empty" in llm.users[2] and "bin 1 has 2 pills (red, blue)" in llm.users[2]
    agent.handle("why did you do that")
    assert "You said: could you tidy up" in llm.users[3]            # the reason is in the STATE
    assert agent.handle("goodbye") is False and mouth.lines[-1] == "Goodbye!"


def test_agent_confirm_before_moving_option():
    agent, arm, mouth, _ = make_agent(["red", "", "", ""], confirm_before_moving=True)
    agent.handle("put the red pill in bin 1")
    assert not arm.moves and mouth.lines[-1].endswith("Shall I?")
    agent.handle("yes")
    assert arm.moves == [("red", "top left", 1)]


def test_agent_writes_a_log(tmp_path):
    cfg = load_config()
    eyes = SimEyes(dict(zip(HOLES, ["red", "", "", ""])))
    agent = Agent(cfg, eyes, SimArm(eyes), Mouth(), None, log_dir=tmp_path)
    agent.handle("put the red pill in bin 2")
    lines = [json.loads(x) for x in agent.log_file.read_text(encoding="utf-8").splitlines()]
    entry = next(x for x in lines if "heard" in x)
    assert any(x.get("event") == "step_done" for x in lines)         # the hands log their steps too
    assert entry["results"][0]["outcome"] == "done" and entry["scene"]["top left"] == "red"


# ================================================================ plan ====
def test_plan_is_balanced_and_colour_free():
    cfg = load_config()
    cfg["dataset"]["episodes"] = 40
    plan = make_plan(cfg)
    assert len(plan) == 40

    def counts(key):
        out = {}
        for r in plan:
            k = key(r)
            out[k] = out.get(k, 0) + 1
        return out
    assert set(counts(lambda r: r["target_hole"]).values()) == {10}
    assert set(counts(lambda r: r["bin"]).values()) == {20}
    assert set(counts(lambda r: (r["target_hole"], r["bin"])).values()) == {5}
    for r in plan:
        layout = json.loads(r["layout"])
        assert layout[r["target_hole"]]                       # the target hole has a pill
        assert r["prompt"] == (f"Pick the pill from the {r['target_hole']} hole "
                               f"and place it in bin {r['bin']}.")
        assert not any(c in r["prompt"] for c in ("red", "blue", "green", "black"))
    sizes = {sum(1 for c in json.loads(r["layout"]).values() if c) for r in plan}
    assert sizes == {1, 2, 3, 4}                  # full and partly empty holders
    colour_at = {}
    for r in plan:
        colour_at.setdefault(r["target_hole"], set()).add(json.loads(r["layout"])[r["target_hole"]])
    assert all(len(v) >= 3 for v in colour_at.values())       # colours keep changing per hole
    assert make_plan(cfg) == plan                 # same seed -> same plan
    import copy
    longer = copy.deepcopy(cfg)
    longer["dataset"]["episodes"] = 60
    assert make_plan(longer)[:40] == plan          # extending keeps recorded episodes valid


# ============================================================= lerobot ====
@pytest.fixture()
def project(tmp_path):
    cfg = load_config()
    cfg["dataset"]["dir"] = str(tmp_path / "datasets")
    cfg["training"]["output_dir"] = str(tmp_path / "outputs")
    return cfg


def test_commands(project, tmp_path):
    lr = LeRobot(project)
    rec = lr.record_cmd("Pick the pill from the top left hole and place it in bin 1.")
    assert rec[0] == "lerobot-record" and "--dataset.num_episodes=1" in rec
    assert any(a.startswith("--robot.cameras={ camera1:") for a in rec)
    assert "--dataset.single_task=Pick the pill from the top left hole and place it in bin 1." in rec
    assert "--resume=true" not in rec
    tr = lr.train_cmd(episodes=[0, 2])
    assert tr[0] == "lerobot-train" and any(a.startswith("--policy.path=") and
                                            a.endswith("models/smolvla_base") for a in tr)
    assert "--policy.scheduler_decay_steps=20000" in tr and "--dataset.image_transforms.enable=true" in tr
    assert "--policy.push_to_hub=false" in tr and "--dataset.episodes=[0, 2]" in tr
    with pytest.raises(FileNotFoundError):
        lr.rollout_cmd("x")
    ckpt = lr.out_dir / "checkpoints"
    for step in ("005000", "020000", "last"):
        (ckpt / step / "pretrained_model").mkdir(parents=True)
        (ckpt / step / "pretrained_model" / "config.json").write_text("{}")
    assert lr.find_policy().parent.name == "020000"
    ro = lr.rollout_cmd("Pick the pill", hole="bottom left", bin_=2)
    assert ro[1:3] == ["-m", "robot.vla_runner"] and ro[ro.index("--hole") + 1] == "bottom left"
    assert ro[ro.index("--bin") + 1] == "2"
    rest = ro[ro.index("--") + 1:]
    assert rest[0] == "--strategy.type=base" and "--task=Pick the pill" in rest
    assert f"--duration={project['vla'].get('duration_s', 45)}" in rest
    assert any(a.startswith("--policy.path=") for a in rest)
    with pytest.raises(ValueError):
        lr.rollout_cmd("x")                        # target mode needs hole and bin
    project["vla"]["target_conditioning"] = False
    plain = lr.rollout_cmd("Pick the pill")
    assert plain[:2] == ["lerobot-rollout", "--strategy.type=base"]
    project["vla"]["target_conditioning"] = True
    assert lr.train_cmd(resume=True)[1].endswith("train_config.json")
    arm = Arm(project, lr)
    assert arm.ready() is None
    assert arm.prompt("red", "top left", 2) == "Pick the pill from the top left hole and place it in bin 2."
    assert arm.prompt("lavender", "bottom right", 1) == "Pick the pill from the bottom right hole and place it in bin 1."


def test_compat_args_wandb_to_trackio(monkeypatch):
    import robot.lerobot_cli as cli
    args = ["--steps=10", "--wandb.enable=false", "--wandb.project=x"]
    # LeRobot 0.7: knows trackio, not wandb -> translated, unknown keys dropped
    monkeypatch.setitem(cli._HELP_CACHE, "fake-new|", "--trackio.enable bool  --steps int")
    assert cli.compat_args("fake-new", args) == ["--steps=10", "--trackio.enable=false"]
    # LeRobot 0.6.2: knows wandb -> unchanged (v1 behaviour)
    monkeypatch.setitem(cli._HELP_CACHE, "fake-old|", "--wandb.enable bool  --wandb.project str")
    assert cli.compat_args("fake-old", args) == args
    # program not found -> unchanged
    monkeypatch.setitem(cli._HELP_CACHE, "fake-none|", None)
    assert cli.compat_args("fake-none", args) == args


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as fake program")
def test_record_session_with_fake_lerobot(project, tmp_path, monkeypatch):
    """A fake lerobot-record that adds one episode per call, like the real one."""
    fake = tmp_path / "fake-record"
    fake.write_text(
        "#!/bin/sh\n"
        'for a in "$@"; do case "$a" in --help) echo "--robot.type --robot.port --robot.id '
        '--robot.cameras --teleop.type --teleop.port --teleop.id --display_data --dataset.repo_id '
        '--dataset.root --dataset.num_episodes --dataset.episode_time_s --dataset.reset_time_s '
        '--dataset.push_to_hub --dataset.single_task --dataset.no_stamp --resume"; exit 0;; '
        '--dataset.root=*) d="${a#--dataset.root=}";; --resume=true) r=1;; esac; done\n'
        'if [ -z "$r" ] && [ -d "$d" ]; then echo "folder exists" >&2; exit 1; fi\n'
        'mkdir -p "$d/meta"; n=0; [ -f "$d/meta/count" ] && n=$(cat "$d/meta/count"); n=$((n+1))\n'
        'echo $n > "$d/meta/count"; echo "{\\"total_episodes\\": $n}" > "$d/meta/info.json"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    project["lerobot"]["record_executable"] = str(fake)
    lr = LeRobot(project)
    assert unknown_flags(lr.record_cmd("t", resume=True)) == []
    assert "--dataset.no_stamp=true" in lr.record_cmd("t")
    assert lr.record("first") and lr.total_episodes() == 1
    assert lr.record("second") and lr.total_episodes() == 2

    import robot.plan as plan_mod
    monkeypatch.setattr(plan_mod, "resolve", lambda p: tmp_path / p)
    store = PlanStore(project)
    store.create()
    store.add_take(1, 0)
    store.add_take(2, 1)
    store.mark_bad(1)
    assert store.good_episodes() == [0] and store.bad_episodes() == [1]
    assert store.todo()[0]["id"] == 2             # the bad one comes back


# ============================================================== ollama ====
def test_ollama_client_against_a_local_fake_server():
    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"models": [{"name": "qwen2.5:7b-instruct"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.last = req
            self._send({"message": {"content": json.dumps({"pill": True, "color": "red"})}})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        llm = Ollama({"model": "qwen2.5:7b-instruct"}, base_url=url)
        assert llm.status() == "ok"
        assert "not pulled" in Ollama({"model": "qwen2.5vl:7b"}, base_url=url).status()
        assert llm.chat_json("sys", "user", [b"png-bytes"]) == {"pill": True, "color": "red"}
        assert Handler.last["format"] == "json" and Handler.last["messages"][1]["images"]
    finally:
        server.shutdown()
    assert "not reachable" in Ollama({"model": "x"}, base_url="http://127.0.0.1:9").status()


# ========================================================== perception ====
cv2 = pytest.importorskip("cv2")


def draw_table(pills):
    """A synthetic overhead picture: white holder with 4 holes, two black bins."""
    import numpy as np
    img = np.full((480, 640, 3), 215, np.uint8)
    cv2.rectangle(img, (80, 150), (240, 310), (240, 240, 235), -1)
    centres = [(110, 180), (210, 180), (110, 280), (210, 280)]
    bgr = {"red": (40, 40, 220), "blue": (200, 90, 30), "green": (60, 170, 50),
           "black": (25, 25, 25), "yellow": (40, 210, 230), "white": (250, 250, 250)}
    for (x, y), pill in zip(centres, pills):
        cv2.circle(img, (x, y), 16, (205, 208, 200), -1)          # empty hole shadow
        if pill:
            cv2.circle(img, (x, y), 14, bgr[pill], -1)
    for y in (160, 290):
        cv2.rectangle(img, (430, y), (540, y + 110), (30, 30, 30), -1)
    return img, centres


@pytest.fixture()
def eyes_setup(tmp_path):
    from robot.perception import setup_scene
    cfg = load_config()
    cfg["perception"]["scene_file"] = str(tmp_path / "scene.json")
    empty, centres = draw_table([None] * 4)
    cv2.imwrite(str(tmp_path / "empty.png"), empty)
    points = centres + [(430, 160), (540, 270), (430, 290), (540, 400)]
    setup_scene(cfg, str(tmp_path / "empty.png"), points)
    return cfg, tmp_path


def test_perception_opencv_only(eyes_setup):
    from robot.perception import Eyes
    cfg, tmp = eyes_setup
    img, _ = draw_table(["red", None, "black", "blue"])
    cv2.imwrite(str(tmp / "now.png"), img)
    scene = Eyes(cfg).look(use_vlm=False, source=str(tmp / "now.png"))
    assert scene.summary() == {"top left": "red", "top right": "empty",
                               "bottom left": "black", "bottom right": "blue"}
    assert (tmp / "last_look.png").exists() and (tmp / "scene_check.png").exists()
    assert "red pill in the top left hole" in scene.describe()


def test_perception_vlm_only_names_colours_and_bin_check(eyes_setup):
    """Phase 3 rule: OpenCV decides empty/pill; the VLM only names the colour of a pill
    OpenCV is unsure about (pale pill on the white holder), or of every pill on request."""
    from robot.perception import Eyes
    cfg, tmp = eyes_setup
    img, _ = draw_table(["red", None, "white", "green"])
    cv2.imwrite(str(tmp / "now.png"), img)
    vlm = FakeLLM([{"color": "yellow"}])                 # asked ONCE: only the pale pill
    eyes = Eyes(cfg, vlm)
    before = eyes.look(source=str(tmp / "now.png"))
    assert before.used_vlm and not vlm.answers
    assert before.summary() == {"top left": "red", "top right": "empty",
                                "bottom left": "yellow", "bottom right": "green"}
    # "what do you see?": every pill is named, but the VLM can neither add a pill to an
    # empty hole nor overrule a clear OpenCV colour (it once saw pills in an EMPTY holder)
    vlm.answers = [{"color": "blue"}, {"color": "pink"}, {"color": "blue"}]
    allv = eyes.look(source=str(tmp / "now.png"), vlm_all=True)
    assert not vlm.answers
    assert allv.summary() == {"top left": "red", "top right": "empty",
                              "bottom left": "pink", "bottom right": "green"}
    assert allv.hole("top left").vlm_color == "blue"
    after_img, _ = draw_table([None, None, "yellow", "green"])
    cv2.circle(after_img, (480, 210), 14, (40, 40, 220), -1)      # red pill now lies in bin 1
    cv2.imwrite(str(tmp / "after.png"), after_img)
    after = eyes.look(use_vlm=False, source=str(tmp / "after.png"))
    assert not after.hole("top left").occupied
    assert eyes.bin_gained(before, after, 1, "red") is True
    assert eyes.bin_gained(before, after, 2, "red") is False
    assert eyes.bin_gained(before, after, 1, "black") is None


# ======================================================= target numbers ===
def test_target_numbers():
    from robot.target import parse_task, target_dict, target_names, target_vector
    assert target_names(HOLES, 2) == ["target_top_left.pos", "target_top_right.pos",
                                      "target_bottom_left.pos", "target_bottom_right.pos",
                                      "target_bin_1.pos", "target_bin_2.pos"]
    assert target_vector("bottom left", 2, HOLES, 2) == [0, 0, 1, 0, 0, 1]
    assert list(target_dict("Top Left", 1, HOLES, 2).values()) == [1, 0, 0, 0, 1, 0]
    for t, want in [("Pick the pill from the top left hole and place it in bin 1.", ("top left", 1)),
                    ("Pick the pill from the bottom right hole and place it in bin 2.", ("bottom right", 2)),
                    ("pick the pill from the top right hole and place it in bin 2", ("top right", 2)),
                    ("hello", None)]:
        assert parse_task(t, HOLES) == want
    with pytest.raises(ValueError):
        target_vector("middle", 1, HOLES, 2)
    with pytest.raises(ValueError):
        target_vector("top left", 3, HOLES, 2)


def test_auto_stop():
    from robot.vla_runner import AutoStop
    home = [0, 0, 0, 0, 0]
    s = AutoStop(min_s=6, hold_s=1)
    assert not s.update(home, 0.0)
    assert not s.update(home, 2.0)                 # never left: keep going
    assert not s.update([40, 10, 0, 0, 0], 4.0)    # moving to the pill
    assert not s.update([2, 1, 0, 0, 0], 5.0)      # back, but too early
    assert not s.update([2, 1, 0, 0, 0], 6.5)      # back: start the 1 s hold
    assert s.update([1, 1, 0, 0, 0], 7.6)          # held 1 s -> stop
    s = AutoStop(min_s=6, hold_s=1)
    s.update(home, 0.0)
    s.update([40, 0, 0, 0, 0], 3.0)
    s.update([3, 0, 0, 0, 0], 7.0)
    assert not s.update([20, 0, 0, 0, 0], 7.5)     # moved again: hold resets
    assert not s.update([3, 0, 0, 0, 0], 8.0)
    assert s.update([3, 0, 0, 0, 0], 9.1)
    off = AutoStop(enabled=False)
    off.update(home, 0)
    off.update([40, 0, 0, 0, 0], 3)
    assert not off.update(home, 20)


def test_plural_colour_means_all_of_them():
    agent, arm, mouth, _ = make_agent(["red", "red", "blue", "red"])
    agent.handle("put the red pill in bin 2")
    assert not arm.moves and "which one" in mouth.lines[-1].lower()
    agent.handle("put the red pills in bin 2")
    assert [m[1] for m in arm.moves] == ["top left", "top right", "bottom right"]
    assert "First, the red pill in the top left hole." in mouth.lines


def test_wrong_bin_number_keeps_the_question_open():
    agent, arm, mouth, _ = make_agent(["", "", "green", ""])
    agent.handle("put green bottom left")
    assert "which bin" in mouth.lines[-1].lower()
    agent.handle("3")
    assert not arm.moves and "only 2 bins" in mouth.lines[-1]
    agent.handle("2")
    assert arm.moves == [("green", "bottom left", 2)]


def test_not_found_names_the_hole_and_what_is_there():
    agent, arm, mouth, _ = make_agent(["", "red", "blue", ""])
    agent.handle("put the red pill in the top left hole in bin 1")
    assert not arm.moves
    assert mouth.lines[-1] == ("I do not see a red pill in the top left hole. I see a red pill in "
                               "the top right hole and a blue pill in the bottom left hole.")


def test_llm_must_not_guess_a_bin():
    """Retest 26 Nov: 'put green bottom left' went to bin 1 - the LLM had guessed it.
    Phase 4: the validator refuses a bin nobody said; the LLM then asks."""
    llm = FakeLLM([plan(("bottom left", 1)), reply("ask", "Into which bin, 1 or 2?"),
                   plan(("bottom left", 2))])
    agent, arm, mouth, _ = make_agent(["", "", "green", ""], llm=llm)
    agent.handle("put green bottom left")
    assert not arm.moves and mouth.lines[-1] == "Into which bin, 1 or 2?"
    assert "did not say bin 1" in llm.users[1]
    agent.handle("2")
    assert arm.moves == [("green", "bottom left", 2)]
