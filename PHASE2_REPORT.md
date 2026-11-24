# Phase 2 report: persistent runtime + GPU placement (24 Nov 2026)

Everything here was built and tested **without moving the arm** (a pretend "mock" arm
with the real policy on the GPU). The real-arm test is yours, see "Your robot test".
Env `gpu` and `lerobot\` were not touched (tests there: 46 passed, 3 skipped, v1 commands unchanged).

## What I did

- **One persistent runtime** (`robot/runtime.py`). The VLA is loaded and the arm connected **once**.
  Each pill = set the 6 target numbers + the sentence + start. No reload between pills.
  It uses LeRobot 0.7's documented `RolloutController` with **RTC** (next chunk computed while the arm moves).
- **Robot plugin `so101_target`** (`plugins/so101_target`), a real LeRobot plugin, installed in `robot_v2`
  (`lerobot-rollout --robot.type=so101_target` works). No more monkeypatching.
  - It keeps the name `so_follower`, so it uses your **existing calibration file** (checked, not changed).
  - Thread-safe `set_target(hole, bin)`. The target numbers never reach the motors (tested).
  - Pictures for the rest of the program come from the robot's own cameras (`latest_frame`):
    the camera is opened only once (needed on Windows).
  - Also a **mock** robot (no hardware) for desk tests.
- **Arm phase tracker** (`robot/arm_phases.py`): REST, REACH, GRASP, CARRY, RELEASE, RETURN, DONE,
  only from joint and gripper numbers. It also tells **if a pill is in the gripper**
  (gripper closes to about 9 on a pill, about 3 when empty).
- **Warm-up**: one inference before the greeting, while the arm stands still.
- **Stall detector**: no progress, so the policy restarts with a fresh state (no reload, no trip home), then gives up.
  If the pill was already released, the arm drives home smoothly instead
  (a restart could reach into the empty hole again, as seen in v1).
- **Watchdog** (180 s, safety only) and **emergency stop key Esc**: the arm **holds** where it is.
  After that, no new move until the arm was driven home.
- **Automatic recovery**: if the inference engine dies anyway, it reloads once (about 17 s), says so and retries.
- **GPU plan** (`robot/gpu_plan.py`, `config.yaml` section `gpus`): one Ollama server per GPU, pinned by GPU
  UUID; the VLA and Whisper are pinned inside the program.
- **Measurement tools**: `python main.py gpu-report`, `python main.py phase-check`.
- `chat`, `voice`, `move`, `test-vla` use the persistent runtime in env `robot_v2` (v1 way in env `gpu`).
- Saved your change request as `CHANGE_REQUEST_v2.md`, so every phase can re-read it.

**Correction to my Phase 1 report:** I wrote "the `.pos` rule is gone". That is only true for
building datasets. At **runtime**, LeRobot 0.7 still passes only `.pos` / `.vel` values of a real
robot as state (`rollout/context.py:570`). Our target names end in `.pos`, so they are passed.

## Files

- New: `robot/runtime.py`, `robot/arm_phases.py`, `robot/phase_check.py`, `robot/gpu_plan.py`,
  `robot/gpu_report.py`, `robot/estop.py`, `robot/mock_frames.py`,
  `plugins/so101_target/` (plugin + `pyproject.toml`), `tests/test_runtime_v2.py`,
  `CHANGE_REQUEST_v2.md`, `PHASE2_REPORT.md`.
- Changed: `main.py` (new commands, v2 paths), `config.yaml` (new `runtime`, `gpus`, `vla.phases`),
  `robot/perception.py` (can take pictures from the robot), `robot/check_model.py` (`--num-steps`),
  `README.md` (v2 section, safety table), `requirements_v2.txt`, `.gitignore`.

## Tests

- `python -m pytest tests -q`: **robot_v2: 48 passed, 1 skipped. gpu: 46 passed, 3 skipped.**
- New tests (`tests/test_runtime_v2.py`, 16): phase tracker (full move, empty grasp, small release,
  no release, continuous mode), GPU plan, health parser, and the runtime's supervisor with a fake
  controller: 3 moves without reload, emergency stop + "go home first", stall restart, stall after
  release (go home), switch at release, automatic reload, plugin target numbers and stripping.

## Measured numbers

**Phase tracker on your 48 recordings** (`python main.py phase-check`): **48 of 48** episodes: all phases
found and a pill in the gripper. **The arm stood still at rest for 8.6 s (median, 7.1 to 12.1 s)
before it moved.** The model learned that wait. This is very likely the main reason for "shakes for
10 to 15 s before it moves". Phase 5 fixes it (trimmed data). Until then the stall detector waits 20 s.

**Runtime (mock arm, real policy on GPU 1):**

| | measured |
|---|---|
| load once (policy + connect + warm-up) | 16.5 to 18.8 s |
| warm-up inferences | first 0.6 to 1.1 s, second 0.3 to 0.5 s |
| control loop | 30.0 Hz in every run, loop work 0.8 ms per tick |
| policy turnaround (RTC), 10 flow steps (as trained) | 797 to 828 ms (worst 1016) |
| policy turnaround (RTC), 5 flow steps | **469 ms** (worst 594) |
| emergency stop: call to policy stopped | **31 ms** (one control tick) |
| next pill after "back at rest" | left rest after 0.9 to 1.0 s (mock), no reload |

**GPU memory and speed** (`python main.py gpu-report`, logs/gpu_report_*.json):

| model | GPU | memory | speed |
|---|---|---|---|
| smolVLA | 1 | 1.2 GB (2.8 GB while running with RTC) | 484 to 683 ms per inference (sync, 10 steps) |
| LLM qwen2.5:7b-instruct | 0 | 4.5 GB, 100 % on GPU | first word 0.06 to 0.09 s, 100 to 104 tokens/s |
| VLM qwen2.5vl:7b | 1 | 5.1 GB, 100 % on GPU | 0.21 to 0.26 s per hole picture |
| Whisper medium | 0 | about 2 GB | 2.9 s of speech heard in 0.4 s, word for word right |
| Kokoro voice | CPU | - | one sentence in about 1 s |

`nvidia-smi` with everything loaded: **GPU 0: 10 185 / 11 264 MiB** (screens + LLM + Whisper),
**GPU 1: 5 796 / 11 264 MiB** (VLA + VLM). During the runtime load test: GPU 0 8.1 GB, GPU 1 6.4 GB.
(Ollama numbers the GPUs differently from nvidia-smi: "GPU 0" first put both models on GPU 1.
Now pinned by UUID, checked.)

**Does the VLA get slower when the others work?** (VLA inference, median)

| while ... | time | change |
|---|---|---|
| nothing else | 683 ms | - |
| VLM looks (same GPU, other program) | 735 ms | +8 % |
| LLM writes (other GPU, other program) | 896 ms | +31 % |
| Whisper listens (other GPU, SAME program) | 1103 ms | +62 % |

So: sharing a GPU costs little; the CPU side matters more. Whisper must run in its own process
(Phase 4).

**Control loop under load** (mock arm, LLM and VLM busy all the time, 1 move each):

| flow steps | grace | turnaround under load | "actions ran out" | engine died |
|---|---|---|---|---|
| 10 | 1 s (LeRobot default) | 969 ms | yes | **yes** (needed a reload) |
| 10 | 3 s (new default) | 953 ms (worst 1016) | 7 times (arm holds briefly = stop and go) | no |
| 5 | 3 s | **656 ms** (worst 829) | **0** | no |

**Fewer flow steps, offline accuracy** (`check-model`, 020000, 32 checks): 10 steps **81 %**,
5 steps **88 %**, 3 steps **88 %** (differences are within noise).

**Robot-side settings** (only reported, not changed; identical in LeRobot 0.6.2 and 0.7.0):
`max_relative_target` = off (no step limit), motor P = 16, I = 0, D = 32, gripper torque limit 50 %,
gripper protection current 250, overload torque 25 %.

## Your robot test

Do these at the robot, in this order. Before each command that moves the arm, the program asks
**"Ready? Arm will move."**. Type `y` only when you stand at the robot with a hand near the power switch.
**Esc** stops the arm at once (it holds); the power switch always works.

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
```

1. **Setup check** (no arm movement):
   `python main.py check`
   You should see `[ OK ] Runtime: persistent, LeRobot 0.7.0`, `[ OK ] Robot plugin so101_target`
   and the GPU plan line.

2. **Desk test** (no arm movement, 2 to 3 minutes):
   `python main.py runtime-test --mock`
   You should see "loaded in about 17 s", then 3 steps "done", "model loaded once".

3. **One pick-and-place on the arm** (first time LeRobot 0.7 talks to the motors):
   pill in the TOP LEFT hole, bins empty, arm in rest pose.
   `python main.py runtime-test --steps "top left:1"`
   - If it asks *"Press ENTER to use provided calibration file ... or type 'c'"*: press **ENTER only**
     (never `c`).
   - You should see `loaded in ~17 s`, then `[arm] step 1: REACH after ~9 s` (the learned wait,
     expected for now), then GRASP, CARRY, RELEASE, RETURN, and `done ... pill in gripper: True`.
   - Watch: shaking at rest before it moves? Smooth motion or stop-and-go?

4. **Emergency stop**: pill in TOP RIGHT.
   `python main.py runtime-test --steps "top right:2"`
   While the arm moves, press **Esc**. It must stop and hold. Then the program asks
   "ENTER = drive it home slowly": press ENTER, it goes home in 3 s.

5. **Three pills in a row (the main Phase 2 test)**: pills in TOP LEFT, TOP RIGHT, BOTTOM LEFT.
   `python main.py runtime-test --steps "top left:1, top right:2, bottom left:1"`
   You should see 3 times `done`, and between the pills NO loading text. Note the times in the table.

6. **The same with 5 flow steps** (faster, I measured fewer "ran out of actions"): put the pills back.
   `python main.py runtime-test --steps "top left:1, top right:2, bottom left:1" --num-steps 5`
   Tell me: smoother or worse than test 5? Any odd motion?

7. *(optional)* **Accuracy table with the model loaded once**: `python main.py test-vla`
   (compare with v1: 7 of 8). *(optional)* typed chat: `python main.py chat`, then
   "put the red pill in bin 2".

**Please send me:** the console output of tests 3 to 6, the files `logs\runtime_test_*.json` and
`logs\runtime_*.log` (they stay on the PC, they are not pushed), and what you saw (shaking seconds,
smooth or stop-and-go, anything odd).

## Open problems and risks

1. **Not yet run on the real arm.** The first connect uses LeRobot 0.7's new motor driver. If it fails,
   send me the output. v1 in env `gpu` still works unchanged.
2. **The model waits about 9 s at rest** before it moves (learned from the recordings). Expected until Phase 5.
3. **Decision for you: flow steps 10 or 5.** 5 is faster (469 vs 800 ms) and did not run out of actions
   under load, offline accuracy the same. Your test 6 decides. Default stays 10 (as trained) until you say.
4. **GPU 0 is nearly full** (10.2 of 11.3 GB) with screens + LLM + Whisper. More programs on the screen
   could push it over. Fallback: Whisper `small` or on CPU (Phase 4 measures this).
5. **Whisper slows the VLA by 62 % when in the same program**, so it goes into its own process in Phase 4.
6. The VLM said "pill: true, white" for my test crop of an **empty** hole. Wrong; Phase 3 checks the crop and prompt.
7. In the mock tests the policy never walks fully home (the mock plays a looped video), so "drive home smoothly"
   always finished the move. On the real arm the policy should walk home itself; the logs will show which.
8. Switch point `release` (no trip home between pills) is built and unit-tested but not tried: Phase 5.
9. Only 2 of 4 GPUs work (Windows code 43 on 2 cards). Still needs hands-on checking.
10. The spoken "stop" comes in Phase 4 (now: Esc key and power switch).

## Next: Phase 3 (after you type "start with the next phase")

Live view + real-time perception + scene events:
- a live window (about 15 fps, own thread) with the overhead camera, hole circles, bin boxes, detected
  colour per hole, arm phase, current target, last heard / said; option for the wrist camera;
- pictures only from the robot's camera (one owner); a simulated live view for `chat --sim`;
- continuous OpenCV detection with smoothing (a hole changes only after N stable frames), ignored while
  the arm is over the holder;
- scene events (pill added / removed / colour changed / holder empty) announced in speech with a debounce;
- VLM only on demand; check its crop and prompt (it said "pill" for an empty hole).
