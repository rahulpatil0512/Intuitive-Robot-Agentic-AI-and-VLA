# Phase 2 report: persistent runtime + GPU placement (24 Nov 2026)

Everything here was built and tested **without moving the arm** (a pretend "mock" arm
with the real policy on the GPU). The real-arm test is yours, see "Your robot test".
Env `gpu` and `lerobot\` were not touched (tests there: 52 passed, 3 skipped, v1 commands unchanged).

## Update after robot test 1 (24 Nov 2026, afternoon)

Rahul ran tests 1 to 6 on the arm. What was seen, what the logs say, and what I changed:

| What you saw | Cause (from the logs) | Fix |
|---|---|---|
| Step 2 picked + placed the top-right pill, then went **back to the empty top-right hole**; bottom left never ran (`stalled`). | **Bug.** The phase tracker took its gripper "rest" value from the pose at connect. That pose is read with the **torque off**: the real gripper reads ~12 there, not 2.6. Every gripper threshold was ~10 too high, so GRASP/CARRY/RELEASE were seen at wrong moments or never. The stall detector then thought "no progress" and **restarted the policy with the same target** → into the emptied hole. After 2 restarts it gave up and stopped the whole sequence. | Gripper reference is now **absolute (2.6, from the recordings)**. A move is finished when the arm went far out (50°+) and is back at rest for 1 s, even if a gripper phase was missed. **The policy is never restarted once the arm went out.** Standing still 15 s / not done 90 s after leaving rest → slow trip home, step reported as `stuck`/`timeout`, **next pill still runs**. |
| Step 1 ended with "back home by smooth return" although the arm was still working (multiple attempts). | Same bug: the tracker thought it was already in RETURN and cut the move after 25 s. | Same fix. |
| Shaking 7 to 8 s at rest before it lifts, "trying hard but cannot". | Mostly the **learned wait**: the recordings stand still 8.6 s (median) before moving, the model copies it, and its rest-pose actions jitter. With 10 flow steps it got worse: the next action chunk (~0.8 s) arrived only ~70 ms before the arm ran out of actions, so the arm often **held ~0.7 s, then jerked on** (logs: "RTC actions exhausted ... fresh actions after 0.7 s"). | **5 flow steps are now the default** (0.47 s per chunk, plenty of margin, no "exhausted" in any 5-step log). The wait itself is fixed by training on trimmed data in **Phase 5** (your training command). |
| After lifting, it moves "a little faster than usual". | Expected: v2 plays the actions at the recorded speed without pauses. v1 stopped the arm for every new chunk (stop-and-go), so v1 looked slower. | None needed. Tell me if it feels unsafe; a speed limit can be added. |
| Several tries to pick the top-right pill. | Model accuracy (offline check: 81 to 88 %). Not a runtime bug. | Phase 5 (trimmed data, more training). |
| 2 to 3 fast up/down movements in a few seconds (test 5). | The wait/start mix of the model, plus the restarts of the bug above (each restart = a fresh start). | Restarts after going out are gone; 5 steps make chunks steadier. If you still see it, the new traces will show it. |
| Test 6 (5 flow steps) felt smoother. | Matches the logs (no starvation). | Default is now 5 (`config.yaml runtime.policy_overrides`). Back to 10: set it to `{}`. |
| Emergency stop (Esc) + "ENTER = drive home". | Worked. | - |
| First connect asked about the calibration file; you pressed ENTER. | LeRobot 0.7 found other values in the motors than in `so_follower\follower.json` (the file from 6 Oct, the one the 48 recordings were made with). ENTER wrote that file's values back into the motors. Why they differed: I cannot tell from the logs. | Nothing to do. **If v1 (env `gpu`) now asks the same question, tell me**: then the two LeRobot versions store the motor values differently. |

New: every move writes a **30 Hz trace** (`logs\trace_*.csv`: joints, gripper, the command sent, phase).
With these I can tune the thresholds on real data instead of the recordings.

Tests after the fix: robot_v2 **54 passed, 1 skipped**; env gpu 52 passed, 3 skipped; phase-check on the
48 recordings still **48/48**; mock run 3 of 3 done, turnaround 469 ms, 0 starved ticks.
New tests replay exactly the failures above (torque-off gripper value, missed grasp + "came home",
arm frozen out on the board, endless retries).

## Update after robot test 2 (24 Nov 2026, 15:53, with the 30 Hz traces)

| Step | Result | What the trace shows |
|---|---|---|
| 1 top left | `done`, pill held | Waited 25.8 s at rest (one restart at 20 s), then a clean pick. |
| 2 top right | `done` | **Five empty grasps** (gripper closed to ~2.6 = nothing in it), held the pill at 26 s, released over bin 2, home. The fix worked: no trip back to an emptied hole. |
| 3 bottom left | `stalled` | Never left rest in 60 s (3 x 20 s). This was the "shaking for more than a minute". |

**Why it waits and shakes at rest.** In the traces the command (`cmd_shoulder_lift`) starts a lift
again and again (4 -> 12 -> 23 degrees), the arm rises a few degrees, then the NEXT action chunk
(0.5 s later) pulls it back to rest. Each new chunk throws away its first ~14 actions (the time it
was computing). LeRobot's RTC only makes a new chunk follow the previous plan for `execution_horizon`
actions, default **10**, so nothing the arm actually ran was guided: every chunk was an independent new
guess, "stay" or "go", and a started lift was cancelled by the next "stay". (The model also learned
to wait ~8.6 s at rest; that part is fixed by trimmed training data in Phase 5.)

**Changes:**
- RTC `execution_horizon` **10 -> 30** (`config.yaml runtime.rtc`): a new chunk now follows the old plan
  past the thrown-away part, so a started lift should continue. This could only be checked in the code
  and with the mock (its camera is a looped video, so the mock cannot judge it). **Your test decides.**
  New option to compare: `--rtc-horizon 10` (old) or `--rtc-horizon 30`.
- Phase tracker, checked by replaying your 3 traces:
  - a grasp counts only if the gripper **stays closed 0.3 s** (short dips while moving are ignored);
  - **empty grasp, then a new try** is now recognised (`REGRASP`), and "pill held" follows the last grasp.
    Step 2 replays as 5 empty grasps, a real grasp at 26 s, release at 33.5 s;
  - release threshold 3 -> 2: your gripper opens only to ~12 over the bin (it was told 14), step 1's
    release is now seen.
  - `phase-check` on the 48 recordings: still 48/48.
- Tests: robot_v2 55 passed, 1 skipped; env gpu 53 passed, 3 skipped.

### Re-test, please (about 10 minutes)

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
```

A. Pills in TOP LEFT, TOP RIGHT, BOTTOM LEFT, bins empty, arm at rest:
   `python main.py runtime-test --steps "top left:1, top right:2, bottom left:1"`
   The header must say `flow steps: 5 ..., RTC horizon: 30`. Watch: how long it waits/shakes before
   each lift, and whether a started lift continues or sinks back.
B. Only if A looks worse than before: put the pills back and run the same with `--rtc-horizon 10`.

Send me: console output, `logs\runtime_test_*.json`, `logs\runtime_*.log`, `logs\trace_*.csv`,
and the waiting seconds you saw.

## Update after robot test 3 (24 Nov 2026, 16:22, RTC horizon 30): Phase 2 closed

**All 3 pills picked and placed, 3 x `done`, no restart, no reload, 90.7 s in total.**

| Step | first lift (trace) | you saw | grasps | move time |
|---|---|---|---|---|
| 1 top left -> bin 1 | 17.0 s | shakes 15 to 17 s | 3 empty, 4th held the pill | 49.8 s |
| 2 top right -> bin 2 | 2.6 s | 1 to 2 s | 1, held | 18.6 s |
| 3 bottom left -> bin 1 | 8.7 s | about 10 s | 1, held | 22.3 s |

Before (test 2, horizon 10): 25.8 s, (step 2), and more than 60 s without a lift. Health: 30 Hz loop,
policy turnaround 484 ms (worst 516), **0 starved ticks**. The tracker read every phase right
(`REGRASP` x3 in step 1, release at a gripper of only ~12 over the bin).

What is left, and where it is fixed:
- Started lifts still sink back a few times before the real lift (step 1: 5 times, step 3: 3 small ones).
  That is the learned wait at rest (8.6 s in the recordings): **Phase 5** (trimmed data).
- **Step 1 is special:** at connect the gripper stands open (~11, torque off). The recordings always start
  with a closed gripper (2.6). The trace shows the model first closing the gripper slowly for ~14 s.
  A possible fix: drive only the gripper to 2.6 before the first pick. That moves the arm, so I did
  **not** do it; it is a question for you (open problem 11).
- Empty grasps (3 in step 1): model accuracy, **Phase 5**.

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

1. ~~Fixes only desk-tested~~: robot test 3 passed (3 of 3 pills, see above).
2. **The model waits ~8 s at rest and jitters there** (learned from the recordings). Fix in Phase 5 (trimmed data, retraining).
3. **Flow steps: 5 is now the default** (your test 6 + the logs). `{}` in `runtime.policy_overrides` = back to 10.
3a. Gripper thresholds are still the ones measured on the recordings (now on the right absolute scale).
   The new traces will show whether the real arm needs other values.
4. **GPU 0 is nearly full** (10.2 of 11.3 GB) with screens + LLM + Whisper. More programs on the screen
   could push it over. Fallback: Whisper `small` or on CPU (Phase 4 measures this).
5. **Whisper slows the VLA by 62 % when in the same program**, so it goes into its own process in Phase 4.
6. The VLM said "pill: true, white" for my test crop of an **empty** hole. Wrong; Phase 3 checks the crop and prompt.
7. In the mock tests the policy never walks fully home (the mock plays a looped video), so "drive home smoothly"
   always finished the move. On the real arm it walked home itself (robot test 1: `DONE` at 30 to 43 s).
8. Switch point `release` (no trip home between pills) is built and unit-tested but not tried: Phase 5.
9. Only 2 of 4 GPUs work (Windows code 43 on 2 cards). Still needs hands-on checking.
10. The spoken "stop" comes in Phase 4 (now: Esc key and power switch).
11. **Question for you:** close only the gripper (to 2.6, slowly) once after connect, before the first
    pick? It would likely remove most of step 1's extra wait. It moves the gripper, so only with your OK.

## Next: Phase 3 (after you type "start with the next phase")

Live view + real-time perception + scene events:
- a live window (about 15 fps, own thread) with the overhead camera, hole circles, bin boxes, detected
  colour per hole, arm phase, current target, last heard / said; option for the wrist camera;
- pictures only from the robot's camera (one owner); a simulated live view for `chat --sim`;
- continuous OpenCV detection with smoothing (a hole changes only after N stable frames), ignored while
  the arm is over the holder;
- scene events (pill added / removed / colour changed / holder empty) announced in speech with a debounce;
- VLM only on demand; check its crop and prompt (it said "pill" for an empty hole).
