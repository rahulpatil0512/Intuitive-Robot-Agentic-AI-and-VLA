"""Tests for the v2 runtime parts (Phase 2). No robot, no GPU needed.

The runtime's supervisor (move / stall / watchdog / emergency stop / switch point)
is tested against a FAKE controller and a fake arm that plays a scripted movement.
The LeRobot plugin is tested with its mock robot (needs LeRobot 0.7 -> skipped in env gpu).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot.body.arm_phases import PhaseConfig, PhaseTracker  # noqa: E402
from robot.config import load_config  # noqa: E402
from robot.gpu_plan import plan  # noqa: E402
from robot.body.runtime import MoveResult, VLARuntime, parse_health  # noqa: E402

REST = [-6.0, 0.9, -0.3, 77.8, -97.0]
G_REST = 2.6


def trajectory(pill: bool = True, release: float = 16.0, come_back: bool = True):
    """A pick-and-place like the recordings: (away from rest in degrees, gripper), per sample."""
    carry = 9.0 if pill else 2.8
    seq = [(0, G_REST)] * 5                              # waiting at rest
    seq += [(a, G_REST) for a in range(0, 120, 20)]      # reach
    seq += [(120, 25.0)] * 4                             # open over the hole
    seq += [(120, carry)] * 8                            # grasp + carry
    seq += [(90, release)] * 3                           # release over the bin
    seq += [(60, 3.0)] * 2
    if come_back:
        seq += [(a, 3.0) for a in range(60, -1, -20)] + [(0, G_REST)] * 30
    else:
        seq += [(60, 3.0)] * 400                         # stays away
    return seq


def joints_at(away: float):
    return [REST[0] + away] + REST[1:]


# ============================================================ phase tracker ===
def test_phase_tracker_full_move_and_pill():
    cfg = PhaseConfig(hold_s=0.2)
    tr = PhaseTracker(cfg)
    for i, (away, g) in enumerate(trajectory(pill=True)):
        tr.update(joints_at(away), g, now=i * 0.05)
    assert tr.done
    assert [e.phase for e in tr.events] == ["REACH", "GRASP", "CARRY", "RELEASE", "RETURN", "DONE"]
    assert tr.pill_held() is True and not tr.release_missing


def test_phase_tracker_empty_grasp_and_small_release():
    tr = PhaseTracker(PhaseConfig(hold_s=0.2))
    for i, (away, g) in enumerate(trajectory(pill=False)):
        tr.update(joints_at(away), g, now=i * 0.05)
    assert tr.pill_held() is False                      # gripper closed to ~3 = nothing in it
    tr2 = PhaseTracker(PhaseConfig(hold_s=0.2))          # release opens only to 13 (like episode 10)
    for i, (away, g) in enumerate(trajectory(release=13.0)):
        tr2.update(joints_at(away), g, now=i * 0.05)
    assert tr2.done and "RELEASE" in [e.phase for e in tr2.events]


def test_phase_tracker_no_release_still_finishes():
    seq = [(0, G_REST)] * 3 + [(120, 25.0)] * 3 + [(120, 9.0)] * 8 + [(a, 9.0) for a in range(100, -1, -20)]
    seq += [(0, 9.0)] * 30
    tr = PhaseTracker(PhaseConfig(hold_s=0.2))
    for i, (away, g) in enumerate(seq):
        tr.update(joints_at(away), g, now=i * 0.05)
    assert tr.done and tr.release_missing


def real_arm_trajectory(gripper_open=21.0, pill=9.9, release=13.0):
    """Like the robot test 2026-11-24: first sample = torque-off connect pose (gripper ~12)."""
    seq = [(0, 12.4)] * 3 + [(0, G_REST)] * 5            # torque on: the gripper closes to 2.6
    seq += [(a, G_REST) for a in range(0, 120, 20)]
    seq += [(120, gripper_open)] * 4 + [(120, pill)] * 8
    seq += [(90, release)] * 3 + [(60, 3.0)] * 2
    seq += [(a, 3.0) for a in range(60, -1, -20)] + [(0, G_REST)] * 30
    return seq


def test_phase_tracker_absolute_rest_gripper_real_arm():
    """Regression 2026-11-24: rest gripper from the torque-off pose (12) broke every phase."""
    tr = PhaseTracker(PhaseConfig(hold_s=0.2))               # rest_gripper from config = 2.6
    for i, (away, g) in enumerate(real_arm_trajectory()):
        tr.update(joints_at(away), g, now=i * 0.05)
    assert [e.phase for e in tr.events] == ["REACH", "GRASP", "CARRY", "RELEASE", "RETURN", "DONE"]
    assert tr.events[1].gripper == 9.9                       # GRASP when it closed ON the pill
    assert tr.pill_held() is True
    # the old behaviour (reference = connect pose, 12.4) gets it wrong:
    old = PhaseTracker(PhaseConfig(hold_s=0.2, rest_gripper=None), rest_gripper=12.4)
    for i, (away, g) in enumerate(real_arm_trajectory()):
        old.update(joints_at(away), g, now=i * 0.05)
    assert old.pill_held() is not True


def test_phase_tracker_came_home_without_visible_grasp():
    """The gripper never crossed the 'opened' line, but the arm went out and came home: done."""
    seq = [(0, G_REST)] * 3 + [(a, G_REST) for a in range(0, 121, 20)] + [(120, 11.0)] * 10
    seq += [(a, 5.0) for a in range(120, -1, -20)] + [(0, G_REST)] * 30
    tr = PhaseTracker(PhaseConfig(hold_s=0.2))
    for i, (away, g) in enumerate(seq):
        tr.update(joints_at(away), g, now=i * 0.05)
    assert tr.done and tr.grasp_missing


def test_phase_tracker_small_hop_is_not_done():
    """Lifting a little and sinking back (the waiting 'shake') is NOT a finished move."""
    seq = [(0, G_REST)] * 3 + [(20, G_REST)] * 5 + [(0, G_REST)] * 40
    tr = PhaseTracker(PhaseConfig(hold_s=0.2))
    for i, (away, g) in enumerate(seq):
        tr.update(joints_at(away), g, now=i * 0.05)
    assert not tr.done and not tr.went_far and tr.at_rest_for(48 * 0.05) > 1.0


def test_phase_tracker_empty_grasp_then_retry():
    """Robot test 2026-11-24, step 2: closed on nothing (11 -> 2.6), opened again, then held the pill."""
    seq = [(0, G_REST)] * 3 + [(a, G_REST) for a in range(0, 121, 20)]
    seq += [(120, 21.0)] * 4 + [(120, 2.6)] * 10                 # empty grasp
    seq += [(120, 20.0)] * 4 + [(120, 9.1)] * 10                 # second try: pill
    seq += [(60, 9.1)] * 5 + [(60, 12.0)] * 3                    # small real release (~12)
    seq += [(a, 2.6) for a in range(60, -1, -20)] + [(0, G_REST)] * 30
    tr = PhaseTracker(PhaseConfig(hold_s=0.2))
    for i, (away, g) in enumerate(seq):
        tr.update(joints_at(away), g, now=i * 0.05)
    names = [e.phase for e in tr.events]
    assert names == ["REACH", "GRASP", "CARRY", "REGRASP", "GRASP", "CARRY", "RELEASE", "RETURN", "DONE"]
    assert tr.regrasps == 1 and tr.pill_held() is True and not tr.release_missing


def test_phase_tracker_need_close_first():
    tr = PhaseTracker(PhaseConfig(grasp_settle_s=0.0), rest_joints=REST, rest_gripper=G_REST)
    tr.need_close_first = True
    tr.update(joints_at(90), 16.0, now=0)               # still open from the last release
    tr.update(joints_at(90), 16.0, now=0.1)
    tr.update(joints_at(90), 4.0, now=0.2)              # closes on the way
    assert tr.phase == "REACH"                           # not a grasp
    tr.update(joints_at(120), 25.0, now=0.3)
    tr.update(joints_at(120), 9.0, now=0.4)
    assert tr.reached("GRASP")


# ================================================================ GPU plan ===
def test_gpu_plan_mapping():
    cfg = {"gpus": {"vla": 1, "whisper": 0, "llm": 0, "vlm": "1", "ollama_ports": {0: 11435, 1: 11436}},
           "llm": {}, "vlm": {}}
    p = plan(cfg)
    assert p["visible"] == [1, 0]
    assert p["devices"] == {"vla": "cuda:0", "whisper": "cuda:1"}
    assert p["ollama_urls"] == {"llm": "http://127.0.0.1:11435", "vlm": "http://127.0.0.1:11436"}
    cpu = plan({"gpus": {"vla": 0, "whisper": "cpu", "llm": 1, "vlm": 1}})
    assert cpu["visible"] == [0] and cpu["devices"]["whisper"] == "cpu"
    assert cpu["ollama_urls"]["llm"] == "http://127.0.0.1:11436"         # default 11435 + gpu


def test_parse_health_lines():
    lines = ["14:02:01 I lerobot.rollout.status: Rollout: loop 29.7/30 Hz · over budget 2/149 · starved 1 · "
             "turnaround 812.0 ms (worst 990.0) · GPU 5.12/11 GiB",
             "14:02:06 I lerobot.rollout.status: Rollout: loop 30.0/30 Hz · starved 0 · "
             "turnaround 840.0 ms (worst 1010.0)"]
    h = parse_health(lines)
    assert h["loop_hz"] in (29.7, 30.0) and h["turnaround_worst_ms"] == 1010.0 and h["starved_ticks"] == 1


# ===================================================== runtime supervisor ====
class FakeController:
    """Stands in for LeRobot's RolloutController: only the calls the runtime makes."""

    def __init__(self, rt):
        self.rt, self.running, self.failed, self.stopped = rt, False, False, False
        self.failure_traceback = None
        self.starts = self.ends = 0
        self.tasks = []

    def start(self):
        self.running = True
        self.starts += 1
        return True

    def end_segment(self):
        self.running = False
        self.ends += 1
        return True

    def set_task(self, t):
        self.tasks.append(t)
        return True

    def reset(self):
        self.running = False
        self.rt.arm_away = 0.0
        self.rt._rollout_events.put(("reset_done", time.monotonic()))
        return True


class FakeArm:
    def __init__(self):
        self.targets = []

    def set_target(self, hole, bin_):
        self.targets.append((hole, bin_))


class ScriptedArm(threading.Thread):
    """Feeds observations to the runtime while the fake policy 'runs' (like the robot thread)."""

    def __init__(self, rt, scripts, dt=0.01):
        super().__init__(daemon=True)
        self.rt, self.scripts, self.dt = rt, list(scripts), dt
        self.halt = threading.Event()

    def run(self):
        seq, i, segment = None, 0, 0
        while not self.halt.is_set():
            if self.rt.controller.running:
                if seq is None or self.rt.controller.starts != segment:    # a new run segment began
                    segment = self.rt.controller.starts
                    seq, i = (self.scripts.pop(0) if self.scripts else [(0, G_REST)]), 0
                away, g = seq[min(i, len(seq) - 1)]
                i += 1
                self.rt._on_observation({**{f"{j}.pos": v for j, v in zip(
                    ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], joints_at(away))},
                    "gripper.pos": g}, time.monotonic())
            else:
                seq = None
            time.sleep(self.dt)


@pytest.fixture()
def fake_rt(tmp_path):
    cfg = load_config()
    cfg["vla"]["phases"] = {"hold_s": 0.05, "grasp_settle_s": 0.03}   # fast fake arm (~15 ms per sample)
    cfg["runtime"] = {"stall_leave_s": 0.4, "stall_retries": 1, "watchdog_s": 10, "stall_still_s": 0.5,
                      "return_limit_s": 0.6, "move_limit_s": 3.0, "switch_point": "rest", "trace": True}
    events = []
    rt = VLARuntime(cfg, mock=True, on_event=lambda k, d: events.append(k), log_dir=tmp_path)
    rt.controller = FakeController(rt)
    rt.robot = FakeArm()
    rt.rest_joints, rt.rest_gripper = list(REST), G_REST
    rt.loaded = True
    rt.events = events
    return rt


def test_runtime_three_moves_no_reload(fake_rt):
    arm = ScriptedArm(fake_rt, [trajectory(), trajectory(), trajectory()])
    arm.start()
    res = fake_rt.run_steps([("top left", 1), ("top right", 2), ("bottom left", 1)])
    arm.halt.set()
    assert [r.outcome for r in res] == ["done", "done", "done"]
    assert fake_rt.robot.targets == [("top left", 1), ("top right", 2), ("bottom left", 1)]
    assert fake_rt.controller.tasks[1] == "Pick the pill from the top right hole and place it in bin 2."
    assert fake_rt.controller.starts == 3                 # a fresh segment per pill, never a reload
    assert all(r.pill_held for r in res) and fake_rt.state["state"] == "idle"


def test_runtime_estop_blocks_until_home(fake_rt):
    arm = ScriptedArm(fake_rt, [trajectory(come_back=False)])
    arm.start()
    threading.Timer(0.3, fake_rt.estop, args=("test",)).start()
    res = fake_rt.run_steps([("top left", 1), ("top right", 2)])
    assert [r.outcome for r in res] == ["estop"] and not fake_rt.controller.running
    assert fake_rt.move("top right", 2).outcome == "needs_home"
    assert fake_rt.go_home() is True and fake_rt.state["state"] == "idle"
    arm.halt.set()


def test_runtime_stall_restart_then_stalled(fake_rt):
    arm = ScriptedArm(fake_rt, [[(0, G_REST)] * 10000, [(0, G_REST)] * 10000])   # never leaves rest
    arm.start()
    r = fake_rt.move("bottom right", 2)
    arm.halt.set()
    assert r.outcome == "stalled" and r.restarts == 1
    assert "restart" in fake_rt.events and "stalled" in fake_rt.events
    assert fake_rt.controller.starts == 2 and not fake_rt.needs_home   # still at rest: no trip home needed


def test_runtime_stall_after_release_goes_home_not_restart(fake_rt):
    arm = ScriptedArm(fake_rt, [trajectory(come_back=False)])
    arm.start()
    r = fake_rt.move("top left", 1)
    arm.halt.set()
    assert r.outcome == "done" and "finish_home" in fake_rt.events and r.restarts == 0


def test_runtime_never_restarts_after_going_out(fake_rt):
    """Regression 2026-11-24: the gripper phases were missed, the stall detector restarted the
    SAME target and the arm reached into the emptied hole. Now: came home = done, next pill."""
    step2 = [(0, G_REST)] * 3 + [(a, G_REST) for a in range(0, 121, 20)] + [(120, 11.0)] * 15
    step2 += [(a, 5.0) for a in range(120, -1, -20)] + [(0, G_REST)] * 60
    arm = ScriptedArm(fake_rt, [trajectory(), step2, trajectory()])
    arm.start()
    res = fake_rt.run_steps([("top left", 1), ("top right", 2), ("bottom left", 1)])
    arm.halt.set()
    assert [r.outcome for r in res] == ["done", "done", "done"]
    assert "no grasp was seen" in res[1].note
    assert sum(r.restarts for r in res) == 0 and fake_rt.controller.starts == 3
    assert fake_rt.robot.targets[-1] == ("bottom left", 1)
    assert all(Path(r.trace).is_file() for r in res)         # 30 Hz traces written


def test_runtime_stuck_out_goes_home_and_continues(fake_rt):
    """Arm freezes out on the board (not released): smooth home, 'stuck', the next pill still runs."""
    frozen = [(0, G_REST)] * 3 + [(a, G_REST) for a in range(0, 121, 20)] + [(120, 25.0)] * 100000
    arm = ScriptedArm(fake_rt, [frozen, trajectory()])
    arm.start()
    res = fake_rt.run_steps([("top left", 1), ("top right", 2)])
    arm.halt.set()
    assert [r.outcome for r in res] == ["stuck", "done"]
    assert res[0].restarts == 0 and "stuck" in fake_rt.events and "home" in fake_rt.events
    assert fake_rt.controller.starts == 2 and not fake_rt.needs_home


def test_runtime_move_limit(fake_rt):
    """Keeps moving out there for too long (e.g. trying again and again): home, 'timeout'."""
    busy = [(0, G_REST)] * 3 + [(a, G_REST) for a in range(0, 121, 20)]
    busy += [(100 + (k % 2) * 20, 25.0) for k in range(100000)]
    arm = ScriptedArm(fake_rt, [busy])
    arm.start()
    r = fake_rt.move("top right", 2)
    arm.halt.set()
    assert r.outcome == "timeout" and r.restarts == 0 and not fake_rt.needs_home


def test_runtime_switch_at_release(fake_rt):
    arm = ScriptedArm(fake_rt, [trajectory() + trajectory()])          # one long segment, two pills
    arm.start()
    res = fake_rt.run_steps([("top left", 1), ("top right", 2)], switch_point="release")
    arm.halt.set()
    assert [r.outcome for r in res][0] == "switched"
    assert fake_rt.controller.starts == 1                 # the policy never stopped between the pills


def test_runtime_engine_failure_reloads_once(fake_rt):
    fake_rt.controller.failed = True
    fake_rt.controller.failure_traceback = "RuntimeError: RTC actions exhausted"
    calls = []

    def fake_recover():
        calls.append(1)
        fake_rt.controller.failed = False             # a fresh engine after the reload
        return True
    fake_rt.recover = fake_recover
    arm = ScriptedArm(fake_rt, [trajectory()])
    arm.start()
    res = fake_rt.run_steps([("top left", 1)])
    arm.halt.set()
    assert calls == [1] and res[0].outcome == "done" and "reload" in res[0].note
    assert "recover" in fake_rt.events


def test_move_result_ok():
    assert MoveResult("top left", 1, outcome="done").ok and not MoveResult("x", 1, outcome="estop").ok


# ================================================== LeRobot plugin (0.7+) ===
def _plugin():
    from robot.body.runtime import import_plugin, persistent_available
    if not persistent_available():
        pytest.skip("needs LeRobot 0.7 (env robot_v2)")
    return import_plugin()


def test_plugin_target_numbers_and_stripping():
    P = _plugin()
    from lerobot.robots.utils import make_robot_from_config
    robot = make_robot_from_config(P.SO101TargetMockConfig(id="t"))
    assert robot.name == "so_follower"                    # same calibration file as so101_follower
    names = [k for k, v in robot.observation_features.items() if v is float]
    assert names[6:] == ["target_top_left.pos", "target_top_right.pos", "target_bottom_left.pos",
                         "target_bottom_right.pos", "target_bin_1.pos", "target_bin_2.pos"]
    robot.connect()
    seen = []
    robot.add_listener(lambda obs, t: seen.append(obs["target_bin_2.pos"]))
    robot.set_target("bottom left", 2)
    obs = robot.get_observation()
    assert obs["target_bottom_left.pos"] == 1.0 and obs["target_bin_2.pos"] == 1.0 and seen == [1.0]
    sent = robot.send_action({**{k: 1.0 for k in robot.action_features}, **robot.get_target()})
    assert set(sent) == set(robot.action_features)        # target keys never reach the motors
    assert robot.latest_frame("camera1").shape == (480, 640, 3)
    with pytest.raises(ValueError):
        robot.set_target("middle", 1)
    with pytest.raises(ValueError):
        robot.set_target("top left", 3)
    robot.disconnect()


def test_plugin_matches_training_names():
    P = _plugin()
    from robot.body.target import target_names
    holes = load_config()["scene"]["holes"]
    assert P.target_names(holes, 2) == target_names(holes, 2)


# ===================================== safety: runtime.mock must be honoured ===
def test_make_runtime_honours_config_mock(monkeypatch):
    """chat used make_runtime(cfg) with a default mock=False, which ignored runtime.mock: true
    and connected the REAL arm (found in Phase 3). The config must decide unless told otherwise."""
    from robot.app import assemble as main
    import robot.gpu_plan
    import robot.body.runtime
    seen = []

    class FakeRT:
        def __init__(self, cfg, mock=None, **kw):
            seen.append(mock)
            self.mock = mock

        def load(self):
            return {"total_load_s": 0, "load_policy_and_connect_s": 0}

    monkeypatch.setattr(robot.body.runtime, "VLARuntime", FakeRT)
    monkeypatch.setattr(robot.gpu_plan, "plan", lambda cfg: {"devices": {"vla": "cpu"}})
    cfg = load_config()
    cfg["runtime"]["mock"] = True
    main.make_runtime(cfg, quiet=True)
    cfg["runtime"]["mock"] = False
    main.make_runtime(cfg, quiet=True)
    main.make_runtime(cfg, mock=True, quiet=True)
    assert seen == [True, False, True]


def test_runtime_soft_stop_at_rest_cancels_without_moving(fake_rt):
    """Phase 4 pause/cancel: the arm still waits at rest -> the move ends at once, nothing to undo."""
    arm = ScriptedArm(fake_rt, [[(0, G_REST)] * 10000, trajectory()])
    arm.start()
    threading.Timer(0.2, fake_rt.request_soft_stop).start()
    r = fake_rt.move("top left", 1)
    assert r.outcome == "cancelled" and not fake_rt.needs_home and fake_rt.state["state"] == "idle"
    r2 = fake_rt.move("top left", 1)               # the flag is gone: the next move runs normally
    arm.halt.set()
    assert r2.outcome == "done"


def test_runtime_soft_stop_after_leaving_rest_finishes_the_pick(fake_rt):
    """Once the arm is out, a pause must not leave a pill hanging: the pick is finished."""
    arm = ScriptedArm(fake_rt, [trajectory()])
    arm.start()

    def when_out():
        while not (fake_rt._tracker and fake_rt._tracker.left_rest):
            time.sleep(0.005)
        fake_rt.request_soft_stop()
    threading.Thread(target=when_out, daemon=True).start()
    r = fake_rt.move("top left", 1)
    arm.halt.set()
    assert r.outcome == "done" and not fake_rt._soft_stop.is_set()


def test_runtime_holds_for_a_hand_then_goes_on(fake_rt):
    """8 Dec: a hand over the holder -> the arm holds (the policy segment ends) and goes on with a
    fresh segment when the hand is gone; the waiting time does not count for the stall detector."""
    arm = ScriptedArm(fake_rt, [trajectory()])
    fake_rt.hold(True, "hand in the way")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", fake_rt.move("top left", 1)))
    t.start()
    time.sleep(1.0)                                      # longer than stall_leave_s: no restart, no stall
    assert "hold" in fake_rt.events and not fake_rt.controller.running and "r" not in out
    assert fake_rt.state.get("held") == "hand in the way"
    arm.start()
    fake_rt.hold(False)
    t.join(10)
    arm.halt.set()
    assert out["r"].outcome == "done" and "hold_end" in fake_rt.events and out["r"].restarts == 0


def test_runtime_cancel_while_held_at_rest_ends_the_move(fake_rt):
    fake_rt.hold(True, "hand in the way")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", fake_rt.move("top left", 1)))
    t.start()
    time.sleep(0.4)
    fake_rt.request_soft_stop()
    t.join(5)
    fake_rt.hold(False)
    assert out["r"].outcome == "cancelled"
