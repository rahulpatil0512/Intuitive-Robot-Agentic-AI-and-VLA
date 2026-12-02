# CHANGES v2

What changed from v1 (tag `v1-working`, env `gpu`) to v2 (env `robot_v2`), why, and the measured
numbers before and after. Details are in the phase reports `PHASE1_REPORT.md` ... `PHASE5_REPORT.md`.

> **Open until the Phase 5 robot test:** the numbers of the retrained model (section 3, rows
> marked "next week"). Everything else here is measured.

## The short version

| Wish (CHANGE_REQUEST_v2, section 2) | v1 | v2 |
|---|---|---|
| 1. Latest LeRobot | 0.6.2 (patched) | **0.7.0**, unpatched, robot plugin `so101_target` |
| 2. No shaking, faster motion | waits and jitters 2 to 18 s at rest before a pick | cause found and measured (a learned 8 s wait in the recordings); retrained on trimmed data: **result next week** |
| 3. A smart agent | rule reader + LLM cross-check | **the LLM plans**, fixed code only checks safety; 43 of 45 test sentences right, **0 wrong moves** |
| 4. Continuous pick and place | new LeRobot process per pill | **one runtime**, loaded once; no reload between pills |
| 5. No time limit per move | fixed time per move; a stuck move needed a reload | stall detector restarts the policy (no reload), watchdog only as a safety net |
| 6. Load everything first | models loaded on first use | everything loads before the greeting; chat reply 1.65 s, "stop" 0.34 s |
| 7. Live camera view | one photo per question | **live window**, detection 10 times per second, spoken scene changes |
| 8. Use all GPUs | 1 GPU | fixed GPU plan for the 2 working cards (2 of 4 show Windows error 43) |
| 9. Always listening | listens only between tasks | ears / brain / hands / eyes / mouth run at the same time; talk during a move, tasks are queued |

## 1. LeRobot 0.7.0 in a new env (Phase 1)

- New conda env `robot_v2` (Python 3.12, torch 2.11.0+cu128, LeRobot 0.7.0, versions pinned in
  `requirements_v2.txt`). The env `gpu` and `lerobot\` of v1 are **untouched** (your backup uses them).
- The target numbers are now a real LeRobot **robot plugin** (`plugins\so101_target`) instead of a
  monkeypatch. It uses the same calibration file.
- Same trained model, same result: `check-model` **81 %** target accuracy in 0.6.2 and in 0.7.0.
- Model feasibility on an 11 GB card without bfloat16: ACT, Diffusion Policy and smolVLA fit;
  pi0 / pi0.5 / GR00T (about 3 B parameters) do not (table in `PHASE1_REPORT.md`).

## 2. One persistent runtime (Phase 2)

| | v1 | v2 |
|---|---|---|
| model load | before **every** pill, 20 to 40 s | **once**, 16.5 to 18.8 s (load + connect + warm-up) |
| next pill | reload, then start | starts 0.9 to 1.0 s after "back at rest" (mock arm) |
| how actions are made | stop and go: the arm waits for every new chunk | RTC: the next chunk is computed while the arm moves |
| policy time per chunk | - | 797 to 828 ms (10 flow steps) -> **469 ms** (5 flow steps, now the default) |
| control loop | - | 30.0 Hz, 0.8 ms work per tick, 0 starved ticks |
| emergency stop (Esc) | Ctrl+C / power switch | the policy stops in **31 ms** (one tick), the arm holds |
| 3 pills in a row on the arm | 3 separate runs | **3 of 3 done, no reload, 90.7 s** in total (robot test 3, 24 Nov) |

Also new: an arm phase tracker (rest, reach, grasp, carry, release, return) from the joint values,
which also tells whether a pill is in the gripper (48 of 48 recordings recognised); a stall
detector; a 180 s watchdog; a 30 Hz trace of every move (`logs\trace_*.csv`).

## 3. Shaking and slow motion (Phases 2 and 5)

**Cause, measured:** the 48 recordings stand still for **8 s** (median, 6.3 to 11.4 s) before the
first motion. The model copied this wait: at rest it predicts "wait" most of the time and the
small wiggle of those predictions is the shaking you saw. Offline, only **11 %** of its chunks at
rest start a real move (expected wait about 9 chunks). On the robot: 1.8 to 18.3 s before the arm
left its rest pose (Phase 3).

| What was done | Effect |
|---|---|
| RTC execution horizon 10 -> 30 | a new chunk follows the old plan; the 3-pill test passed without a restart |
| 5 flow steps instead of 10 | 38 % faster inference, offline accuracy 88 % (10 steps: 81 %) |
| fp16 / bf16 autocast | no gain on this card (571 / 541 ms vs 522 ms): not used |
| trimmed copy of the dataset (`trim-dataset`), only 0.5 s of rest kept | 40 428 -> 28 204 frames (30 % less); your demonstrations themselves are not changed |
| retraining on the trimmed copy | **next week**: target accuracy, start share, wait on the robot |

| Retrained model vs old | old (020000) | new |
|---|---|---|
| target accuracy offline (`check-model`, 5 flow steps) | 88 % | next week |
| chunks at rest that start a move (start check) | 11 % | next week |
| wait at rest on the robot | 1.8 to 18.3 s | next week |
| `test-vla` on the robot | 7 of 8 (v1) | next week |
| switch point `release` (straight from the bin to the next pill) | - | next week |

Honest limit: the arm moves at the speed of your demonstrations, about **17 s of real motion per
pill**. Faster than that needs faster demonstrations, not training.

Multi-GPU training of one model is **not possible on this Windows PC** (no NCCL; gloo crashes on GPU
data, tested). One training per GPU works; real multi-GPU training needs Linux / WSL2.

## 4. Live view and real-time perception (Phase 3)

| | v1 | v2 |
|---|---|---|
| how it looks | a photo when it needs one ("Let me take a look") | the camera runs all the time, one owner shares the pictures |
| empty or pill | VLM on a small crop | OpenCV against the empty-holder picture: 4 of 4 pills, 4 of 4 empty holes |
| VLM on the whole holder | - | named 4 colours in an **empty** holder (0 of 8 right) -> now only names colours |
| detection | - | 9.4 to 9.7 checks per second, about 1 ms each |
| a new pill is seen / said | - | after 0.8 s / about 2.5 s ("I can see a red pill in the top left hole now.") |
| live window | - | about 13 pictures per second, hole circles, bins, arm state, last heard / said |

## 5. The agent (Phases 4 and 5)

- **The LLM plans, fixed code only checks safety.** The LLM (qwen2.5:7b-instruct) gets what the
  eyes see, what the arm does, the waiting steps and the last sentences, and answers with a JSON
  plan. Fixed code checks every plan: the hole exists and has a pill, the bin exists **and you said
  it**, the colours match, "except / skip" is respected. One repair round; still unsafe -> it asks.
- **Fixed code before the LLM** (27 Nov): "stop" anywhere in a sentence stops at once;
  "act as ...", "ignore your instructions" (prompt injection) and "from the bin back into the hole"
  get a fixed answer without the LLM; other topics get "Sorry, I can only help with the pills on
  this table."

| Evaluation set (`eval-agent`, real LLM, no arm) | correct | wrong moves | time per sentence |
|---|---|---|---|
| qwen2.5:3b, before the new plan checks | 34 of 38 | 3 | 0.33 s |
| qwen2.5:3b | 35 of 38 | 0 | 0.36 s |
| **qwen2.5:7b-instruct** (used), 26 Nov | 37 of 38 | **0** | 0.53 s |
| **qwen2.5:7b-instruct**, 27 Nov, 7 new sentences (injection, other topics, bin -> hole) | **43 of 45** | **0** | 0.48 s |

The 2 not counted as correct asked back instead of acting (safe).

## 6. Load first, then real time (Phase 4)

`python main.py latency` (pretend arm, 26 Nov), from the end of your sentence:

| | before Phase 4 | after |
|---|---|---|
| chat reply heard (median) | 2.23 s | **1.65 s** |
| "Put the red pill in bin 2": "Okay." heard and the arm gets the move | - | **0.89 s** |
| "Stop" reaches the arm | - | **0.34 s** (Whisper; the decision itself takes no time) |
| "I stopped." heard after "stop" | 1.3 s | ready at once (made at start-up) |

Load at start (before the greeting): VLA 17 s, Whisper 5 to 7 s, LLM 4 to 8 s, VLM 5 to 9 s, voice
about 9 s, partly in parallel.

## 7. GPUs (Phases 1, 2 and 4)

Only 2 of the 4 RTX 2080 Ti work (the other 2 show Windows error code 43).

| GPU | What | Memory |
|---|---|---|
| 0 | Windows desktop, LLM (4.5 GB), Whisper in its own process (2.1 GB) | about 10.2 of 11.3 GB |
| 1 | smolVLA (1.2 GB, 2.8 GB while running), VLM (5.1 GB) | about 5.8 of 11.3 GB |

| VLA inference on GPU 1 ... | time |
|---|---|
| alone | 485 ms |
| while the LLM writes / Whisper listens (GPU 0) | 501 / 498 ms (+3 %) |
| while the VLM looks (same GPU) | **1023 ms (x2.1)** -> the VLM is now never asked while the arm moves |

Whisper inside the same program slowed the VLA by 62 % (Phase 2); in its own process: +3 %.

## 8. Always listening (Phases 4 and 5)

- Five parts at the same time: **ears** (microphone always on, Whisper in its own process),
  **brain** (LLM + checks), **hands** (task queue), **eyes** (live), **mouth** (one speech queue with
  priorities: safety first).
- Talk during a move: questions are answered at once, new tasks are queued, waiting steps can be
  changed ("skip the blue one", "do the red one first"), "cancel everything else".
- Stop / wait / continue are decided by fixed code without the LLM.
- Barge-in: talk for 0.3 s while the robot talks and it stops and listens; if it was not you
  (too short, its own voice, a noise), it says the cut sentence again (27 Nov). Its own voice is
  not taken as a sentence. Optional wake word ("robot").
- Every sentence, decision, plan check, queue change and arm event is in `logs\session_*.jsonl`.

## 9. Tests

| | v1 | v2 |
|---|---|---|
| automatic tests (`python -m pytest tests -q`) | 37 | **122 passed, 1 skipped** (env robot_v2); 120 passed, 3 skipped in env gpu (only run there) |
| test sentences against the real LLM | - | 45 (`data\eval_sentences.json`) |

## 10. Known limits

- The arm is as fast as your demonstrations (about 17 s of motion per pill).
- Missed grasps (Phase 2 and 3 robot tests) are model accuracy; trimming does not fix them. More
  recordings of the grasp would.
- A white pill on the white holder is hard to see.
- 2 of 4 GPUs do not work; multi-GPU training needs Linux.
- Barge-in and the own-voice filter are tuned on one microphone and speaker setup; with loud
  speakers next to the microphone a headset is safest.
