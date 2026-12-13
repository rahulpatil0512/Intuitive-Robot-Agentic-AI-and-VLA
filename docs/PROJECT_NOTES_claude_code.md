# Project notes added by Claude Code (13 Dec 2026)

These notes go with the Google Doc "Application Project Documentation". Part A checks the facts in
that doc. Part B adds the sections that were missing.

How to read the sources:
- Every number has a source next to it: a file path, a commit hash or a measured value.
- Short names used below:
  - P1 to P6 = `docs/PHASE1_REPORT.md` to `docs/PHASE6_REPORT.md`
  - CR = `docs/CHANGE_REQUEST_v2.md`
  - CH = `docs/CHANGES_v2.md`
  - VS = `docs/vla_study_next_week.md`
  - RD = `E:\Rahul\Application_Project_Rahul\Recorded_Data` (outside the repo)
- File dates are the "last modified" dates of the files (Windows). Checkpoints are written when a
  step is reached, so their dates show when training ran.
- `[unknown]` means no file, log or commit holds the fact.
- Paper quotes: I only quote text I opened on 13 Dec 2026:
  - for most papers, the arXiv abstract page;
  - for ACT and Diffusion Policy, the full arXiv HTML text.
- I did not re-check the quotes already in the Google Doc. I did not open the papers behind them
  in this session.
- The Hugging Face user name is left out on purpose. Dataset ids are written `<hf-user>/...`.

---

# PART A: Fact check of the existing notes

Legend: **OK** = matches the files. **WRONG** = the files say something else (the right value is
given). **PARTLY** = the core is right, but a detail is off or cannot be checked.

## A1. Date of the first smolVLA model that always went top left: "around 18 Nov 2026"

**PARTLY right.** The model was trained over the night of 17 to 18 Nov:
- Checkpoint 005000 was written 17 Nov 19:28 and 020000 on 18 Nov 02:30.
  Source: file dates in `outputs/train/smolvla_intuitive_pills_48/checkpoints/*/training_state/`.
- It was trained on the original `intuitive_pills_48`: all 48 episodes (none left out) and a state
  of 6 numbers. Source: `outputs/train/smolvla_intuitive_pills_48/checkpoints/020000/pretrained_model/train_config.json`.
- The "always top left → bin 1" behaviour is written in CR ("Old model without target numbers:
  always went to top left / bin 1").
- The time of that robot test is [unknown]. It must lie between 18 Nov 02:30 (model finished) and
  18 Nov 13:59, when the repaired copy was made (date of `RD/intuitive_pills_48_target/meta/info.json`).
- Suggested wording: "first smolVLA trained 17–18 Nov (finished 18 Nov 02:30); the top-left
  problem was found on 18 Nov."

## A2. smolVLA retrained with target numbers: 81 % offline, 7 of 8 on the robot (doc: "19 Nov")

**WRONG on the training date. The results are right.**
- **Retraining was on 18 Nov, not 19 Nov.**
  - The target copy was made 18 Nov 13:59 (file date of `RD/intuitive_pills_48_target/meta/info.json`).
  - Checkpoint 005000 was written 18 Nov 17:53 and 020000 on 19 Nov 00:36 (file dates in
    `outputs/train/smolvla_intuitive_pills_48_target/checkpoints/`).
- **The robot test (7 of 8) was on 19 Nov at 13:11.** Source: `logs/vla_test_020000_20261119_131145.csv`.
  - 7 × success, 1 × `missed_grasp` (top left → bin 2).
  - Time per move: 72.1 to 127.2 s.
- **81 %** offline target accuracy:
  - The value is stated in CR.
  - It was measured again on 19 Nov with LeRobot 0.7.0: 81 % over 32 checks, target effect 0.078 (P1, table "Phase 1").
  - The time of the first v1 measurement is [unknown].
  - The same checkpoint with 5 flow steps instead of 10: 88 % (P2, "Fewer flow steps").
- Two training details in the doc are off:
  - **Excluded episodes.** The retrained model left out episodes 17, 26 and 39; the first model
    used all 48. (`train_config.json` of both runs.)
  - **Training time: about 9 h, not "about 10 h".** 005000 → 020000 took 6 h 43 min for 15,000
    steps, which is 1.61 s per step. 20,000 steps × 1.61 s ≈ 8.9 h (my estimate from the checkpoint
    file dates).
- The project move to E: on 19 Nov is **OK**: the copied folders are dated 19 Nov 12:27–12:28, and
  the `*.bak_beforemove` files exist.

## A3. 48 episodes, 40,428 frames, 30 fps, excluded 17/26/39, 42 empty task labels

**OK, all five.** Checked in `RD/intuitive_pills_48/meta/info.json` and its `meta/episodes/*.parquet`.
- 48 episodes, 40,428 frames, 30 fps: OK.
- 42 empty task texts: OK.
  - The 6 episodes that kept a text are **episodes 0 to 5**, all "Pick the pill from the top left
    hole and place it in bin 1."
  - Episodes 6 to 47 have `""`.
- The original `info.json` says `total_tasks: 2`: that is the one real text plus the empty text.
  The repaired copy says `total_tasks: 8`, with 6 episodes per task
  (`RD/intuitive_pills_48_target/meta/`).
- "A wrong dataset setting was approved at first" cannot be checked from the files. [unknown]
- Excluded episodes 17, 26 and 39: OK. They are in `config.yaml` (`training.exclude_episodes`) and in
  every `train_config.json` since the target model (45 episodes used). CR gives the reason as
  "bad grasps".
- The recording date is **OK**: data files are dated **17 Nov 2026, 14:36 to 16:50**.
- Doc says "4 × 2 × 2 colours × 3 takes": the comment in `config.yaml` (line 57) says the same:
  "3 per colour x 2 colours x 4 holes x 2 bins".
- "8 lerobot-record commands of 6 episodes": matches the 6 labelled episodes 0–5. The commands
  themselves are not logged. [unknown]

## A4. trim2: what was trimmed and by which rule

The doc only says "trimmed the idle frames at the start and end". The exact rule, from
`robot/tools/trim_dataset.py` and `config.yaml` section `trim`:
- **What is cut:** only the still frames **before the first motion** and **after the last motion**
  of each episode. Pauses in the middle are never cut (P5, "Is crucial motion cut by the trim? No").
- **"Moving"** means any of the 6 joints (gripper included) is more than **1.0 joint unit**
  (`trim.threshold`) away from its value at rest.
- **Kept:** **0.5 s** of rest before the first motion and after the last one (`trim.keep_s`).
- **First trim (`_trim`, 26 Nov):**
  - The start was taken from the follower (state) or the leader (action), whichever moved first.
  - 40,428 → **28,374** frames. Source: `logs/trim_20261126_162146.json`.
  - Problem: episodes 0 and 30 were not trimmed. The follower "snaps" 4–9 units in the first 0.1 s
    when it is switched on, and that counted as motion (P5, "Update 27 Nov").
- **trim2 (`_trim2`, 27 Nov), the version used for training:**
  - **Start** = the first frame where the **leader arm** (your hand, the `action`) moves.
  - The follower is only measured against its pose after 0.5 s (15 frames), so its start snap is
    ignored. Whichever arm really moves first wins (`motion_bounds()`).
  - **End** = whichever arm stops last (the follower lags behind the leader).
  - Result: 40,428 → **28,204** frames, 30 % less. Source: `logs/trim_20261127_132121.json`.
  - Still time before the first motion: median 7.85 s (6.33 to 11.43 s).
  - Real motion per episode: median 17.35 s (13.83 to 26.17 s).
- **Check of the copy:** state, action and task are identical to the original. Pictures differ by
  at most 1.9 of 255, because the video was encoded again (P5, section 3).
- **Trained on trim2:** smolVLA, ACT and Diffusion Policy (`dataset.repo_id` in their
  `train_config.json`). The VLA study uses it too (`scripts/vla_study/train_round1.ps1`).
- The ACT runtime model trained on trim2: **OK**. `config.yaml` sets `vla.policy_path` to
  `act_intuitive_pills_48_target_trim2/checkpoints/020000`.

## A5. GPU models of all 4 GPUs and their memory

**OK, with two additions.** `nvidia-smi` on 13 Dec 2026:

| index | PCI bus | model | memory | compute capability | driver |
|---|---|---|---|---|---|
| 0 | 17 | RTX 2080 Ti | 11,264 MiB | 7.5 | 610.88 |
| 1 | 65 | RTX 2080 Ti | 11,264 MiB | 7.5 | 610.88 |
| 2 | 66 | RTX 2080 Ti | 11,264 MiB | 7.5 | 610.88 |
| 3 | B3 | RTX 2080 Ti | 11,264 MiB | 7.5 | 610.88 |

- **Missing from the doc:** from 19 Nov to 11 Dec **only 2 of the 4 cards worked**.
  - Windows "error code 43" was on bus 23 and 101 (decimal; that is hex 17 and 65). Source: P1, GPU table.
  - All 4 came back on 11 Dec (commit `e9b5a95`, `config.yaml` comment above `gpus:`).
  - The GPU numbering changed then. The old "GPU 0 / GPU 1" are now GPU 2 / GPU 3.
- "One GPU has about 2 GB used by something else": it is **GPU 2 (bus 66)**, which drives the
  screens.
  - Measured use: 1.4 GB (P4, GPU table), "~1.9 GB" (P1), "~1-1.7 GB" (`train_round1.ps1` header).
- Turing has no bfloat16: OK. It is emulated and slow. GR00T under bf16 autocast ran at 80 s/step
  against 5.5 s/step without it (VS, section 6b, fix 5).

## A6. LeRobot versions per env, Ollama models and ports

**LeRobot: OK, two more envs to add.** Checked with `importlib.metadata` in each env on 13 Dec.

| env | LeRobot | code | Python |
|---|---|---|---|
| `gpu` (v1, backup, never changed) | 0.6.2 | `E:\Rahul\Intuitive_Robot\lerobot`, commit ef88d4e (6 Aug 2026), with local patch `docs/v1/lerobot-v0.6.2-ef88d4e-local-changes.patch` | 3.12.12 |
| `robot_v2` (runtime) | 0.7.0 | `lerobot_latest`, commit 410c095 (5 Nov 2026), not patched | 3.12.16 |
| `robot_vla` (VLA study on Windows, clone of robot_v2) | 0.7.0 | the same `lerobot_latest` (editable) | 3.12.16 |
| `vla` in WSL2 Ubuntu (VLA study round 2) | 0.7.0 | its own clone `~/lerobot`, commit 410c095 | 3.12.16 |

**Ollama models** (`ollama list`, 13 Dec):

| model | size | role |
|---|---|---|
| `qwen3:8b` | 5.2 GB | LLM since 8 Dec (`config.yaml` `llm.model`) |
| `qwen2.5vl:7b` | 6.0 GB | VLM (`vlm.model`) |
| `qwen2.5:7b-instruct` | 4.7 GB | LLM until 8 Dec; still installed |
| `qwen2.5:3b` | 1.9 GB | only used in the 26 Nov evaluation |

**Ports:**
- The program starts **its own** Ollama server per GPU: **11435** for the LLM on GPU 0 and
  **11436** for the VLM on GPU 1 (`config.yaml` `gpus.ollama_ports: {0: 11435, 1: 11436}`).
- Your normal Ollama app is left alone (`gpus.manage_ollama` comment).
- Servers are pinned by GPU UUID, with `OLLAMA_VULKAN=0` (P4, "Problems found", item 1).
- Thinking mode off (`llm.think: false`) and context 8192 tokens (`llm.num_ctx`): **OK**.

## A7. 108-sentence eval: 99 right / 4 asked first / 0 wrong; 264 tests passed, 1 skipped; commit 29dff29

**OK, with one thing missing and one update.**
- Source: `logs/eval_reasoner_qwen3_8b_20261208_124538.json`: 108 cases, correct 99, proposed
  (right but asked first) 4, `wrong_moves` 0, average 2.06 s per sentence.
- **Missing:** 108 − 99 − 4 = **5 cases were not right**. They were not wrong moves either: the robot
  asked or proposed something else instead, which is safe.
- The 108 sentences are 46 held-out reasoning sentences (`data/eval_reasoning.json`) plus the 62
  Phase-4 sentences (`data/eval_sentences.json`).
- The 99/4/0 result is in commit `73fdfed` (8 Dec 12:49). `29dff29` (8 Dec 13:01) only changed the
  greeting and the push-to-talk hint.
- **Newer result (10 Dec, commit `864703a`):** 100 right, 2 right but asked first, 0 wrong moves,
  6 others. Source: `logs/eval_reasoner_qwen3_8b_20261210_141502.json`.
- An in-between run on 10 Dec at 13:35 had 1 wrong move (`..._20261210_133512.json`). That led to
  the `bins_from_words` fix (P6, section 16).
- **Tests:**
  - P6 section 15 says "262 + 2 runtime hold tests" (= 264) for the 8 Dec changes.
  - At commit `29dff29`, pytest **collects 265 tests**. I checked this on 13 Dec in a temporary copy
    of that commit; I only collected them, I did not run them. 265 = 264 + 1 skipped, so this fits.
  - The newest count is **275 passed** (commit `864703a`, 10 Dec).

## A8. Scene details: holder, bins, lamps, cameras 640×480 at 30 fps

- **Cameras:** **OK.**
  - Index 0 = overhead (`camera1`), index 1 = wrist (`camera2`), 640×480 at 30 fps
    (`config.yaml` line 38).
  - The datasets store them as AV1 video at 480×640 and 30 fps (`RD/intuitive_pills_48/meta/info.json`).
  - The overhead camera moved about 10 px between 19 Nov and 10 Dec (P6, section 16).
- **Holder:** **OK.** White, 4 holes (`config.yaml` `scene.holes`, CR "Scene").
  - In the overhead picture a hole is only about 14 px wide and the holes are about 45 px apart
    (P3, "VLM crop and prompt check" and "Live eyes").
  - In real life about 2 cm apart (P6, section 15, "Pointing").
  - **Add:** the hole names are the names used when recording. They are not the image corners:
    "top left" is at x = 485, on the right side of the picture (`data/scene.json`; CR: "NOT
    necessarily the corners as seen in the camera picture").
- **Bins:** **OK.** Two black bins, "bin 1" and "bin 2" (CR, `config.yaml` `scene.bins: 2`).
  - P6 section 14 calls them "black mesh bins". A black pill in a black bin cannot be seen
    (P6, section 9.1).
- **Lamps: cannot be checked.** The files only say "Holder, bins, cameras and lamps exactly where
  they were when recording" (`docs/DEMO_CHECKLIST.md` line 30). "Two LED lamps on an aluminium
  frame" is not in any file. [unknown]

## A9. Other errors I found in the doc (not in your list)

| The doc says | The files say | Source |
|---|---|---|
| "By early September 2026: first recording and training attempts" | The first recordings were **August**: practice sets 11 and 13 Aug, `pill_sort_red_v1` 17 Aug, `pill_sort_6positions` 21–24 Aug. The 108-episode set is **6–7 Oct**. | file dates in RD (see B1) |
| "Late November: mentor asked to move to LeRobot 0.7.0" | It was **before 19 Nov**. Phase 0 + 1 (GitHub, env `robot_v2`, LeRobot 0.7.0) were done on 19 Nov. | commits `1273af4`, `44329cc` (19 Nov); P1 |
| "Up to 8 Dec 2026: ACT became the runtime policy" | ACT became the default on **3 Dec**. | commit `b77571f` ("default model: ACT") |
| "a fixed 45 s episode was too short (raised to 90 s)" | No 90 s anywhere. Old config: `duration_s: 30` (`archive/config_old.yaml`). v1 config: `duration_s: 60` (`git show d2143ff:config.yaml`). A v1 test had 45 s hard-coded (P1, "Code changes"). | as listed |
| "v2: GPU 0 Whisper + LLM, GPU 1 policy + VLM" | True from 24 Nov to 11 Dec. **Since 11 Dec: VLA on GPU 3, LLM on GPU 0, VLM on GPU 1, Whisper on GPU 2** (with the screens). | commit `e9b5a95`, `config.yaml` `gpus:` |
| Round 2 "planned for the week after" | **VLA-JEPA finished** 60,000 steps on 13 Dec (checkpoint 060000, 11:13). **GR00T N1.7 is training** (checkpoint 006000 of 15,000 at 13 Dec 19:46). **pi0.5 not started.** | `D:\Intuitive Robot VLA Models\outputs\*\checkpoints` |
| "smolVLA ... About 10 hours" | about 8.9 h (see A2) | checkpoint file dates |

---

# PART B: Missing sections

## B1. Previous environment and the first datasets

**Old code base ("PharmaBot"), July 2026**
- Folder: `E:\Rahul\Application_Project_Rahul\Intuitive_Robot`.
- Its handoff file `docs/HANDOFF.md` has the status "as of 2026-07-07" and a VLM update dated
  2026-07-28.
- What it had:
  - Silero VAD + faster-whisper + Kokoro;
  - a LangGraph agent with a fixed graph (parse → ambiguity check → clarify / retrieve knowledge →
    safety check → plan → respond);
  - **RAG** (see B8);
  - a keyword safety gate;
  - the VLM and the robot as stubs with frozen JSON schemas;
  - 110 offline tests.
- No robot learning yet: "WP4 VLA integration: NOT DONE" (HANDOFF.md, section 1).
- Why: the plan was to build every module separately and test everything without hardware.
  "Engineering decision, no paper."

**Recorded datasets in RD** (`meta/info.json` and file dates; all SO-101 follower, 30 fps, cameras
`overhead` + `wrist`, state = 6 joints):

| dataset | dates | episodes | frames | task text(s) |
|---|---|---|---|---|
| `pill_sort_practice_2026081x_*` (24 folders) | 11 and 13 Aug | 0 to 6 each (most are empty) | up to 5,318 | "Pick the red capsule and place it in the right bin" |
| `pill_sort_red_v1` | 17 Aug | 35 | 36,651 | same |
| RD top level (its README names `pill_sort_red_v1`) | 17 Aug 15:10–16:10 | 54 | 57,275 | same |
| `pill_sort_6positions` | 21–24 Aug | 73 | 82,961 | "...place it in the black bin" / "...place it in the bin" |
| **`pill_sort_18_holes_1`** (the "100+ episode" set) | **6–7 Oct 2026** | **108** | **119,657** | **one task: "Pick the red pill and place it in the bin"** |

- So the "100+ episodes, one pill" dataset is `pill_sort_18_holes_1`:
  - 108 episodes, recorded on 6 Oct (15:48) and 7 Oct (until 17:06);
  - one red pill;
  - one task text with **no hole and no bin in it**;
  - the name suggests an 18-hole holder. The holder itself is [unknown].
- Calibration: the follower calibration folder (`%USERPROFILE%\.cache\huggingface\lerobot\calibration\robots\so_follower`)
  was last changed on **5 Oct 2026**, the day before the 108-episode recording. P2 says the 48
  recordings use "the file from 6 Oct".
- **Model trained on the old data:** only one checkpoint is left:
  - ACT on `<hf-user>/pill_sort_red_v1` (the 54-episode top-level set) (`E:\Rahul\Application_Project_Rahul\Temp Saves\pill_sort_red_v1_act`);
  - settings: chunk 100, `n_action_steps` 100, learning rate 1e-5, batch 8, planned 80,000 steps, seed 1000;
  - only checkpoint 020000 exists, written 17 Aug 17:25.
  - Its robot result is [unknown].
  - No checkpoint or log of a model trained on `pill_sort_18_holes_1` was found on E: or C:. [unknown]
- **Why we changed the setup:** the old task text never named a hole or a bin, and there was one
  pill. Every 48-episode recording instead has a hole and a bin in its text, with pills in the other
  holes.
  - The written reason is in the Google Doc. The files only show the change itself.
  - PROOF: see the Google Doc ([5], [6], [22]). I did not re-check those papers.
- **Replay demo (track 1):** the 8 takes `pill_replay_p1_b1` to `p4_b2` were recorded on **16 Nov
  2026, 15:34–15:47** (`E:\Rahul\Application_Project_Demo\Intuitive_Robot_Replay\recordings`).
  - Its README: "There is **no VLA and no VLM** here. The arm does not see anything."

## B2. ACT

**Training** (`outputs/train/act_intuitive_pills_48_target_trim2/checkpoints/020000/pretrained_model/train_config.json`):

| setting | value |
|---|---|
| dataset | `intuitive_pills_48_target_trim2` (28,204 frames), 45 episodes (17, 26, 39 left out), state 12 = 6 joints + 6 target numbers |
| steps / batch / seed | 20,000 / 16 / 1000 |
| optimizer | AdamW, lr 1e-5 (backbone also 1e-5), weight decay 1e-4, betas (0.9, 0.999), gradient clip 10 |
| scheduler | none |
| chunk size / n_action_steps / n_obs_steps | 100 / 50 / 1 |
| model | ResNet-18 (ImageNet weights), d_model 512, 4 encoder + 1 decoder layers, CVAE on (`use_vae`), KL weight 10 |
| image augmentation | on |
| AMP | off |
| checkpoints | every 5,000 steps. 005000 at 2 Dec 17:13 … 020000 at 2 Dec 20:14 (file dates) |
| speed | 15,000 steps in 3 h 01 min ≈ 0.72 s/step (my estimate from the dates). Which GPU: [unknown] |
| size | 51.6 M parameters (P1, measured; P6 section 9.2 says 52 M) |

**Results**
- **Offline** (`logs/compare_models_20261203_124216.md`, 5 flow steps setting, 16 recordings × 8 draws):
  - target accuracy **81 %** (32 checks);
  - starts at rest **100 %** (128 of 128);
  - expected wait 1.0 chunk.
- **Runtime speed** (P6 section 12):
  - one ACT plan takes 22 ms at full GPU clock, but about 118 ms when the card drops to 420–690 MHz
    between plans;
  - control loop 29 Hz (commit `b77571f`).
- **Robot `test-vla`, 3 Dec** (the result column is typed in by the operator):
  - `logs/vla_test_020000_20261203_125735.csv`: 1 of 1 success (top left → bin 1). Model per
    `logs/runtime_20261203_125751.log`.
  - `logs/vla_test_020000_20261203_134209.csv`: 3 of 4. Top left → bin 2 = `missed_grasp`. It left
    rest after 0.86–1.23 s.
  - **Not all 8 targets were tested with ACT.**
- **Robot app sessions.** My count of `step_done` events with arm time > 8 s in `logs/session_*.jsonl`.
  The runtime log of the same time names the model. Shorter events are the simulator.

  | day | moves | done | missed | stopped by the person (estop) | "dropped?" | arm time median |
  |---|---|---|---|---|---|---|
  | 3 Dec | 6 | 3 | 2 | 1 | 0 | 24.2 s |
  | 7 Dec | 17 | 7 | 3 | 4 | 3 | 22.0 s |
  | 8 Dec | 24 | 8 | 5 | 7 | 4 | 22.9 s |
  | 10 Dec | 3 | 3 | 0 | 0 | 0 | 17.7 s |

  - These are not clean trials: many moves were stopped on purpose, and several fixes changed
    between sessions.
- **Problems seen with ACT on the robot:**
  - **"Lifts slightly and goes back"** (3 Dec). It turned back at its 2nd chunk when it saw pills in
    the bins: 10 of 16 recorded mid-reach frames, 0 of 16 with the bins hidden.
    Fix: the policy sees empty bins until the release (P6 section 11, commit `b77571f`).
  - **Grasp beside the pill** (7 Dec). Shoulder-pan error > 2° in 8 of 24 predictions with 4 pills
    on the holder, 3 of 24 with the other pills hidden.
    Fix: `vla.only_target_visible` (P6 section 12).
  - **Replanning every 25 actions froze the arm after the grasp** in 3 of 5 picks. Back to 50
    (commit `48c8ad1`, `config.yaml` `policy_overrides_by_type.act`).
  - **Top-left grasp ~7° too far forward** (P6 section 13). Not fixed: it needs more demonstrations.

**Design decisions**
- **ACT as a second policy, then the default (3 Dec).**
  - Why: offline the same target accuracy as smolVLA trim2 (81 %) and 100 % starts, it is fast, and
    it is LeRobot's standard small baseline. It was chosen after the 3 Dec comparison (commit `b77571f`).
  - PROOF [Zhao et al., 2023], Abstract: "we develop a simple yet novel algorithm, Action Chunking
    with Transformers (ACT), which learns a generative model over action sequences."
    https://arxiv.org/abs/2304.13705
- **50 of 100 predicted actions executed, no temporal ensembling.**
  - Why: LeRobot's default for ACT, and the 7 Dec test showed that a shorter replan (25) froze the
    arm after the grasp. Practical, measured on our robot.
  - PROOF [Zhao et al., 2023], Section I (Introduction): "To further improve the smoothness of the
    policy, we propose temporal ensembling, which queries the policy more frequently and averages
    across the overlapping action chunks."
    https://arxiv.org/abs/2304.13705
  - Honest note: the paper proposes temporal ensembling for smoothness. **We did not use it.** This
    is an untested option, not a proven choice.
- **Learning rate 1e-5, batch 16, 20,000 steps.**
  - Why: LeRobot's ACT defaults for lr; batch and steps kept the same as smolVLA so the comparison
    is fair (P5, section 6). Engineering decision, no paper.

## B3. Diffusion Policy

**Training** (`outputs/train/diffusion_intuitive_pills_48_target_trim2/checkpoints/020000/pretrained_model/train_config.json`):

| setting | value |
|---|---|
| dataset | the same trim2, 45 episodes, state 12 |
| steps / batch / seed | 20,000 / 16 / 1000 |
| optimizer | Adam, lr 1e-4, weight decay 1e-6, betas (0.95, 0.999), gradient clip 10 |
| scheduler | cosine with 500 warm-up steps |
| horizon / n_action_steps / n_obs_steps | 64 / 32 / 2 |
| noise scheduler (training) | DDPM, 100 training timesteps |
| model | ResNet-18 (ImageNet weights), crop 228×304, U-Net dims [512, 1024, 2048], spatial softmax 32 keypoints, `drop_n_last_frames` 7 |
| inference on the robot | **DDIM, 10 steps** (`config.yaml` `runtime.policy_overrides_by_type.diffusion`) |
| checkpoints | 005000 at 2 Dec 18:02 … 020000 at 2 Dec 22:43 (≈ 1.12 s/step, my estimate). Which GPU: [unknown] |
| size | 278 M parameters (P6 section 9.2) |

**Results**
- **Offline** (`logs/compare_models_20261203_124216.md`):
  - target accuracy **75 %**;
  - starts at rest **95 %** (121 of 128);
  - expected wait 1.1 chunks.
- **Runtime speed, mock arm** (P6 section 9.2). This test used a Diffusion model with random,
  untrained weights, only to measure speed:
  - DDPM 100 steps: 13.1 Hz loop, 1086 ms per plan;
  - DDIM 10 steps: 27.6 Hz, 133 ms.
- **Robot `test-vla`, 3 Dec** (`logs/vla_test_020000_20261203_125942.csv`, model per
  `logs/runtime_20261203_125957.log`): **2 of 2 success**.
  - Top left → bin 1: left rest after 1.45 s.
  - Top left → bin 2: left rest only after 18.38 s, with 2 stall restarts.
  - Not all 8 targets tested.
- "Pill in a bin" test (P6 section 10.1, recorded first frames): it starts in 58 of 64 with the bins
  empty, but only 22 of 64 with a pill in a bin.

**Design decisions**
- **Diffusion Policy as a second non-VLA baseline.**
  - Why: the other standard LeRobot policy for small datasets; it lets us compare with ACT.
  - PROOF [Chi et al., 2023], Abstract: "We find that the diffusion formulation yields powerful
    advantages when used for robot policies, including gracefully handling multimodal action
    distributions, being suitable for high-dimensional action spaces, and exhibiting impressive
    training stability." https://arxiv.org/abs/2303.04137
- **DDIM with 10 steps at runtime instead of DDPM 100.**
  - Why: with 100 steps the control loop fell to 13.1 Hz, with 10 steps 27.6 Hz (P6 section 9.2).
  - PROOF [Chi et al., 2023], Section 3.4 ("Accelerating Inference for Real-time Control"): "In our
    real-world experiments, using DDIM with 100 training iterations and 10 inference iterations
    enables 0.1s inference latency on a Nvidia 3080 GPU." https://arxiv.org/abs/2303.04137
  - PROOF [Song et al., 2020], Abstract: "We empirically demonstrate that DDIMs can produce high
    quality samples 10× to 50× faster in terms of wall-clock time compared to DDPMs"
    https://arxiv.org/abs/2010.02502

## B4. smolVLA runs (full list) and the VLA study

**smolVLA runs** (from each `train_config.json`). All four have the same settings:
- base `models/smolvla_base`, 20,000 steps, batch 16, seed 1000;
- AdamW lr 1e-4, weight decay 1e-10, betas (0.9, 0.95);
- cosine schedule with 1,000 warm-up steps, decaying to 2.5e-6;
- chunk 50 / n_action_steps 50, vision encoder frozen, `train_expert_only`, 10 flow steps in
  training, image augmentation on.

| run | data | dates (checkpoint files) | offline target / starts at rest | robot |
|---|---|---|---|---|
| `smolvla_intuitive_pills_48` | original, 48 eps, state 6, 42 empty texts | 17 Nov 19:28 → 18 Nov 02:30 | [unknown] | always top left → bin 1 (CR) |
| `smolvla_intuitive_pills_48_target` | target copy, 45 eps, state 12 | 18 Nov 17:53 → 19 Nov 00:36 | 88 % / 11 % (`logs/compare_models_20261127_141911.md`) | 7 of 8 (19 Nov); waits 1.8–18.3 s at rest (P3) |
| `smolvla_intuitive_pills_48_target_trim2` | trim2, 45 eps | 27 Nov 16:13 (005000; WinError 1314 stop), resumed 1 Dec → 020000 at 1 Dec 19:18 | 47 % / 98 % (`..._20261201_230102.md`); **81 % / 98 %** on 3 Dec (`..._20261203_124216.md`) | `test-vla` 2 Dec: 7 success + 1 "other" (top right → bin 2) (`logs/vla_test_020000_20261202_124944.csv`); left rest 1.3–10.56 s |

- **Open question:** the same trim2 checkpoint scored 47 % on 1 Dec and 81 % on 3 Dec.
  - Commit `c99ce92` changed `check_model.py` in between: it added one predict/unnormalise path for
    every policy type and the per-type runtime settings.
  - For smolVLA both paths should give the same numbers. Why the score changed is [unknown].
  - So: **compare offline scores only within one `compare_models` run.**

**VLA study, round 1** (11–12 Dec, Windows, env `robot_vla`, one model per GPU, script `scripts/vla_study/train_round1.ps1`):
- Same data as ACT: trim2, **with** target numbers, 45 episodes.
- 60,000 steps, a checkpoint every 2,000 steps, seed 1000.

| model | GPU | batch | trainable params | key settings (`train_config.json` of 060000) | smoke test speed / memory (VS section 6) | finished |
|---|---|---|---|---|---|---|
| EVO-1 (775M, InternVL3-1B) | 0 | 8 | 122M (stage 1, VLM frozen) | lr 1e-5, cosine, 300 warm-up, chunk 50, fp32 weights, fp16 autocast, flash-attn off | 1.40 s/step, 8.6 GB | 060000 at 12 Dec 17:23 |
| X-VLA (879M) | 1 | 6 | 311M (soft prompts + policy transformer) | lr 1e-4, cosine decay over 60k to 2.5e-6, 1,000 warm-up, chunk 30, empty 3rd camera, cameras renamed | 0.69 s/step, 10.6 GB | 060000 at 12 Dec 12:42 |
| Multitask DiT (249M, CLIP ViT-B/16) | 2 | 8 | 186M | lr 2e-5, cosine, n_action_steps 24 | 0.55 s/step, 9.1 GB | 060000 at 12 Dec 03:54 |

**Round 2** (13 Dec):

| model | where | settings | status |
|---|---|---|---|
| VLA-JEPA | Windows, GPU 2 | `lerobot/VLA-JEPA-Pretrain`, Qwen3-VL frozen in fp16 (`freeze_qwen`; this also switches off its world model), batch 6, lr 1e-4, 5,000 warm-up, chunk 7, 60,000 steps (`train_round2_vla_jepa.ps1`, `train_config.json`) | **finished**: 060000 at 13 Dec 11:13 |
| GR00T N1.7 | WSL2, GPUs 0, 1, 3, FSDP | LoRA r 16 on the action-head transformer + full training of the embodiment encoders/decoder (344M trainable), CPU offload, fp16 compute, `use_bf16=false`, batch 8 per GPU, lr 1e-4, 500 warm-up, chunk 40, 15,000 steps (`train_round2_groot_wsl.sh`, VS section 6b) | **running**: 006000 at 13 Dec 19:46; ≈ 5.2–5.5 s/step |
| pi0.5 | planned: WSL2, GPUs 0, 1, 3 | script `scripts/vla_study/train_round2_pi05_wsl.sh`: written, **not committed and never run** | **not started**. Its Windows CPU test crashed on 13 Dec (see B7) |

- **Results so far: none of the VLA-study models has been evaluated** yet, neither offline
  (`compare-models`) nor on the robot.
- The training loss was not saved to a file: the console output was not logged. [unknown]
- Disk use (measured with folder sizes on 13 Dec): round 1 = 353 GB on E:, VLA-JEPA = 171 GB on D:.

**Design decisions of the study**
- **Same dataset with target numbers for every model.**
  - Why: a fair comparison with ACT and smolVLA.
  - Honest: with the target numbers in the state, the study measures motor skill, not language
    following. A copy without them is planned (VS section 7). Engineering decision, no paper.
- **FSDP across 3 GPUs (GR00T, pi0.5).**
  - Why: fp32 weights (12–14.5 GB) do not fit one 11 GB card, and the cards have no bf16.
  - PROOF [Zhao et al., 2023, PyTorch FSDP], Abstract: "The experimental results demonstrate that
    FSDP is capable of achieving comparable performance to Distributed Data Parallel while
    providing support for significantly larger models with near-linear scalability in terms of
    TFLOPS." https://arxiv.org/abs/2304.11277
- **LoRA on GR00T's action head.**
  - Why: frozen backbone or not, GR00T still trained 1.62B parameters, which ran out of memory.
    LoRA cut it to 344M (VS section 6b).
  - PROOF [Hu et al., 2021], Abstract: LoRA "freezes the pre-trained model weights and injects
    trainable rank decomposition matrices into each layer of the Transformer architecture, greatly
    reducing the number of trainable parameters for downstream tasks."
    https://arxiv.org/abs/2106.09685
  - Honest: pi0.5 is planned with `train_expert_only`, not LoRA. That follows the Cowling preprint
    cited in the Google Doc ([22]), which I did not re-check.
- **CPU offload.**
  - Why: at the 11 GB edge the Windows driver pages GPU memory to RAM, and a step took 40 s.
    With offload it took 5.5 s (VS section 6b, fixes 4–5).
  - PROOF [Ren et al., 2021], Abstract: "ZeRO-Offload enables large model training by offloading
    data and compute to CPU." https://arxiv.org/abs/2101.06840
  - Honest: we use PyTorch FSDP's own CPU offload, not ZeRO-Offload. The idea is the same.
- **Gradient checkpointing (pi0.5).**
  - PROOF [Chen et al., 2016], Abstract: "We show that it is possible to trade computation for
    memory - giving a more memory efficient training algorithm with a little extra computation
    cost." https://arxiv.org/abs/1604.06174
- **fp16 compute with fp32 master weights and fp32 gradient reduction, instead of bf16.**
  - Why: Turing has no bf16. GR00T under emulated bf16 ran at 80 s/step, with fp16 at 5.5 s/step.
  - PROOF [Micikevicius et al., 2017], Abstract: "we recommend maintaining a single-precision copy
    of the weights that accumulates the gradients after each optimizer step."
    https://arxiv.org/abs/1710.03740
- **pi0.5 (planned).**
  - PROOF [Physical Intelligence, 2025], Abstract: π0.5 "uses co-training on heterogeneous tasks to
    enable broad generalization." https://arxiv.org/abs/2504.16054

## B5. Runtime

**One persistent runtime** (P2, `robot/body/runtime.py`)
- LeRobot 0.7's `RolloutController`. The policy is loaded and the arm connected **once**.
- Each pill = set the 6 target numbers + the sentence + start. No reload between pills.
- Load time: 16.5–18.8 s for policy + connect + warm-up (P2).
- Why: v1 started a new `lerobot-rollout` process for every pick. That was "the main cause of
  delays" (CR, section 1), with 20–40 s of model load per pill (CH, section 2).
  Engineering decision, no paper.
- Robot plugin `plugins/so101_target`: a real LeRobot plugin instead of a monkeypatch.
  - Thread-safe `set_target()`. The target numbers never reach the motors (P2).

**Real-time chunking (RTC) for flow policies (smolVLA); sync inference for ACT and Diffusion**
(`runtime.inference: auto`)
- Why: v1 played actions stop-and-go. With RTC the next chunk is computed while the arm moves.
  - Policy turnaround: 469 ms at 5 flow steps; control loop 30.0 Hz; 0 starved ticks (P2).
- PROOF [Black et al., 2025], Abstract: RTC "generates the next action chunk while executing the
  current one, "freezing" actions guaranteed to execute and "inpainting" the rest."
  https://arxiv.org/abs/2506.07339
- PROOF [Shukor et al., 2025, SmolVLA], Abstract: "we introduce an asynchronous inference stack
  decoupling perception and action prediction from action execution, allowing higher control rates
  with chunked action generation." https://arxiv.org/abs/2506.01844
- **RTC execution horizon 10 → 30** (`config.yaml` line 171). With 10, every new chunk was an
  independent guess, and started lifts were cancelled. With 30 the 3-pill test passed with no
  restart (P2, robot tests 2 and 3, 24 Nov). Engineering decision, measured; no paper.
- **5 flow steps instead of 10** (`runtime.policy_overrides: {num_steps: 5}`): inference 522 →
  325 ms (−38 %), offline accuracy 81 % → 88 % (P2, P5 section 4). Engineering decision, measured.
  - fp16 autocast was slower (571 ms) and not used (P5).

**Safety parts of the runtime**
- Watchdog 180 s, for safety only (`runtime.watchdog_s`).
- **Esc** = emergency stop: the policy stops in 31 ms (one tick) and the arm holds (P2).
- The spoken "stop" reaches the arm 0.34 s after the word (P4 latency table).
- Stall detector: still at rest after 8 s → restart the policy, no reload, at most 2 times
  (`stall_leave_s: 8`, `stall_retries: 2`). It was 20 s for the old model (P6 section 6).
- Arm still away from rest for 6 s → slowly home, "stuck" (`stall_still_s: 6`).
- A move that never started is reported honestly: "My arm did not start..." (commit `c99ce92`).
- Arm phase tracker (REST, REACH, GRASP, CARRY, RELEASE, RETURN). It also tells whether a pill is
  in the gripper. 48 of 48 recordings recognised (P2, `robot/body/arm_phases.py`).

**GPU layout** (`config.yaml` `gpus`, since 11 Dec, commit `e9b5a95`)

| GPU | what | memory |
|---|---|---|
| 0 | LLM qwen3:8b (Ollama, port 11435) | about 6 GB at 8192 tokens (P6 section 14: 6.0 GB) |
| 1 | VLM qwen2.5vl:7b (Ollama, port 11436) | 5.1 GB (P2) |
| 2 | Whisper medium (own process) + the screens | about 2 GB + 1.4 GB |
| 3 | the arm policy (ACT about 0.5 GB, smolVLA 1.2–2.8 GB) | (`config.yaml` comment) |

- Why each part has its own card: when the VLA and VLM shared a GPU, VLA inference went from
  485 ms to 1023 ms (×2.1).
- Whisper inside the same process slowed the VLA by 62 %; in its own process, +3 % (P2, P4).
- Engineering decision, measured; no paper.
- **Note:** during the VLA study (11–13 Dec) GPUs 0, 1 and 3 run training. **The robot app cannot
  run on its normal layout until GR00T is finished.**

**Eyes**
- OpenCV compares each hole with the empty-holder picture and reads the colour in HSV.
  - 10 checks per second, about 1 ms each.
  - A hole changes only after 8 equal checks in a row (0.8 s) (P3).
- **Why not the VLM** (measured, P3): on the 14 px holes qwen2.5vl:7b found 1 of 4 pills with small
  crops. With the whole holder it named 4 colours in an **empty** holder (0 of 8 empty holes right).
  OpenCV: 4 of 4 pills and 4 of 4 empty. Engineering decision, measured; no paper.
- VLM only for colours OpenCV is unsure of (white/grey) and for checking finds outside the holder
  (P6 sections 12 and 14).
- Pills in the bins and on the table: blob search inside the white board (P6 section 9.1).
- **Self-alignment to a moved camera** (10 Dec): ECC, a shift + a small turn, about 50 ms, every
  30 s while the arm rests (P6 section 16, `Eyes.align`). PROOF: none found. (The ECC paper,
  Evangelidis & Psarakis 2008, IEEE TPAMI, is not on arXiv; I did not open it.)

**Hand detection** (`robot/senses/hands_watch.py`, `robot/body/hand_guard.py`, commit `73fdfed`)
- **Library: OpenCV only, no learned model.** Three tests together:
  - skin colour in YCrCb (Cr 136–175, Cb 77–130, `config.yaml` `hands:`);
  - different from the empty-table picture;
  - a big blob (≥ 1,800 px).
- **MediaPipe was not used:** it needs numpy < 2 and an older protobuf than LeRobot 0.7 (P6 section 15).
- Tested on 48 recorded episodes: 4,047 pictures with the arm over the holder, **0 false hands**.
  About 5 ms per picture (P6 section 15).
- A hand over the holder for 0.3 s → the arm **holds** (at rest, reach, grasp; not while carrying).
  It goes on 1 s after the hand is gone. "Continue" overrides for 20 s (`safety:` section, P6
  section 15).
- PROOF: none found (no skin-detection paper opened). Engineering decision.

**Pointing** (commit `73fdfed`)
- The fingertip = the blob point farthest from where the hand enters the picture.
- A pill within 40 px of the fingertip, or up to 120 px ahead of it, is the one pointed at
  (`hands.point_near_px`, `point_max_px`).
- Pointing counts for 8 s (`point_window_s`) and goes into the world model as a "POINTING:" line.
  "This one" refers to it.
- Limit: the holes are about 2 cm apart, so point close to the pill (P6 section 15).
- Evaluated: 4 pointing cases in the 108-sentence set, all right (P6 section 15). Not yet tested
  with a real hand on the robot.

**Web app** (P6 section 3)
- Python's own web server on 127.0.0.1 (this PC only), page in `robot/app/web/`, Edge in app mode.
  No new package.
- Flow: a safety checklist → a loading screen per part → "Ready" → the console:
  - live camera with detections and the plan;
  - arm phase, queue and table;
  - conversation;
  - big STOP;
  - End session.
- Every way of ending does the same: arm home, motors off, models off.
- Ready in 15.5–15.9 s in simulation (P6 section 3).

**Voice**
- Whisper medium in its own process (P4).
- **Push-to-talk since 8 Dec** (`listen.push_to_talk: true`): space bar, Talk button or right Ctrl.
  **"Stop" is always heard**, pressed or not.
- Why: the logs showed "dozens of noise snippets" (`config.yaml` comment). The 10 Dec log confirms
  it: 56 of 67 heard snippets were not meant for the robot (B6).
- Kokoro TTS (`af_heart`), on the CPU.

**Logging** (all in `logs/`, git-ignored):

| file | content |
|---|---|
| `session_*.jsonl` | every heard sentence (STT time, dropped or not), every turn (what was said, the reasoner's plan), queue changes, `step_done` (outcome, arm time, time to leave rest, bin pixels), estop, hand holds, scene events, announcements, latency |
| `runtime_*.log` | the LeRobot runtime: model loaded, RTC/sync, task changes |
| `trace_<time>_moveNN_*.csv` | 30 Hz trace of every move: joints, gripper, command sent, phase (P2) |
| `vla_test_*.csv`, `runtime_test_*.json` | robot tests |
| `eval_agent_*.json`, `eval_reasoner_*.json`, `compare_models_*.md/json`, `latency_*.json`, `gpu_report_*.json`, `trim_*.json` | evaluations and measurements |

## B6. All tests and evaluations

**On the robot**

| date | what | result | source |
|---|---|---|---|
| 19 Nov | `test-vla`, smolVLA target 020000, v1 | 7 of 8; top left → bin 2 missed grasp | `logs/vla_test_020000_20261119_131145.csv` |
| 24 Nov | runtime test 2, RTC horizon 10 | 2 of 3 `done`; bottom left never left rest in 60 s | P2 |
| 24 Nov | runtime test 3, RTC horizon 30 | **3 of 3**, no restart, 90.7 s total; lift after 17.0 / 2.6 / 8.7 s | P2 |
| 26 Nov | `chat` on the arm | 4 of 4 placed; left rest after 1.8–18.3 s | P3 |
| 26 Nov | retest 2 | 2 of 2 (2 red pills to bin 2) | P3 |
| 2 Dec | `test-vla`, smolVLA trim2 | 7 success + 1 "other" (top right → bin 2) | `logs/vla_test_020000_20261202_124944.csv` |
| 2 Dec | voice session, smolVLA trim2 | 2 done, 1 stopped on purpose, 1 missed grasp, 1 retry did not start; left rest 1.9–2.8 s | P5 part 2 |
| 3 Dec | `test-vla`, ACT | 1 of 1, then 3 of 4 (missed grasp top left → bin 2) | `..._125735.csv`, `..._134209.csv` |
| 3 Dec | `test-vla`, Diffusion | 2 of 2 (one needed 2 restarts) | `..._125942.csv` |
| 3, 7, 8, 10 Dec | app sessions, ACT | see the table in B2 | `logs/session_*.jsonl` |

**10 Dec session logs.** First analysis; P6 section 16 only covered the scene misreading.
- **12:44 session** (`logs/session_20261210_124425.jsonl`; policy ACT 020000 per `logs/runtime_20261210_124415.log`):
  - **Speech:** 67 snippets heard. 56 dropped because the push-to-talk key was not held, 7
    "nothing understood", 4 accepted. The median Whisper time was 0.42 s.
    - The dropped snippets are side conversations in the room. They contain private talk and are
      **not quoted here**.
  - **Moves:** 3 of 3 `done` at the first attempt.
    - Arm time 17.7, 17.0 and 20.7 s; left rest after 0.78, 0.83 and 0.67 s.
    - Bin pixels went up after each move (for example 0 → 146).
  - **Understanding:**
    - "Pick all the blue pills and put it in bin 2" → a proposal → "Yes." → both blue pills moved.
    - "Pick the odd one out ... bin 1": the first answer was "Is there anything you want me to
      move?" (wrong; reply after 13.19 s). The same sentence again gave the red pill, which was
      right (reply after 3.42 s).
    - This led to the "a plan the planner keeps is proposed, never dropped" fix (commit `864703a`).
  - **Reply times** (`reply_start_s`): 7.67, 0.41, 13.19 and 3.42 s. Slow when the reasoner thinks,
    fast for a confirmation.
  - **Hand guard:** 8 holds, 1.0–7.3 s each.
  - **Stop:** two spoken "Stop." while the arm was idle ("I am not moving.") and one STOP button.
  - **Scene:** wrong announcements such as "a yellow pill on top of the holder", "an orange pill
    on the floor". The cause is the moved camera (P6 section 16).
- **13:14 session** (`..._131446.jsonl`): 16 heard, 1 accepted.
  - "How many pills are there in the pill holder?" → "There are no pills in the pill holder." The
    same session then announced pills in the holder, so the camera reading was wrong.
    Fixed by self-alignment (commit `864703a`).
- **13:32–14:10 sessions:** simulated tests (arm time 0.31 s, "[button]" input). They are not robot data.

**Offline model checks** (`python main.py compare-models`, 5 flow steps, 16 recordings × 8 draws)

| date | model | target accuracy | starts at rest | source |
|---|---|---|---|---|
| 27 Nov | smolVLA target 005000 / 010000 / 015000 / 020000 | 38 / 75 / 88 / 88 % | 13 / 9 / 14 / 11 % | `logs/compare_models_20261127_141911.md` |
| 1 Dec | smolVLA trim2 005000 / 010000 / 015000 / 020000 | 41 / 41 / 41 / 47 % | 99 / 100 / 99 / 98 % | `..._20261201_230102.md` |
| 3 Dec | smolVLA trim2 / ACT / Diffusion (020000 each) | 81 / 81 / 75 % | 98 / 100 / 95 % | `..._20261203_124216.md` |

**Language understanding** (real LLM, no arm)

| date | set | model | result | source |
|---|---|---|---|---|
| 26 Nov | 38 sentences | qwen2.5:7b-instruct | 37 correct, 0 wrong moves, 0.53 s | P4, `logs/eval_agent_qwen2.5_7b-instruct_20261126_160035.json` |
| 26 Nov | 38 | qwen2.5:3b | 35 correct, 0 wrong moves (3 before new checks) | P4, `..._3b_20261126_145811.json` |
| 27 Nov | 45 | qwen2.5:7b-instruct | 43, 0 wrong moves | P5 |
| 2 Dec | 59 / 62 | qwen2.5:7b-instruct | 57 / 60, 0 wrong moves | P6 sections 1 and 9.4 |
| 7 Dec | 62 | qwen2.5:7b-instruct | 61, 0 wrong moves, 0.47 s | `logs/eval_agent_qwen2.5_7b-instruct_20261207_163605.json` |
| 8 Dec | 42 held-out | qwen2.5:7b / qwen3:8b | 32 / 39 right, 2 / 0 wrong moves | `logs/eval_reasoner_*_20261208_111016.json`, `..._111255.json` |
| 8 Dec | 104 | qwen3:8b | 98 right, 4 asked first, 0 wrong moves | `..._20261208_113915.json` |
| 8 Dec | 108 | qwen3:8b | 99 / 4 / 0, 2.06 s | `..._20261208_124538.json` |
| 10 Dec | 108 | qwen3:8b | 100 / 2 / 0, 2.07 s | `..._20261210_141502.json` |

**Latency** (P4, pretend arm, 26 Nov; again on 3 Dec)
- Median chat reply 1.65 s after your last word (2.23 s before Phase 4).
- "Put the red pill in bin 2": the arm got the move after 0.89 s.
- "Stop" reached the arm after 0.34 s.
- 3 Dec: Whisper 0.44 s, reply 1.75 s, stop 0.28 s (P6 section 11).

**Automated tests** (`python -m pytest tests -q`, env robot_v2)

| date | count | source |
|---|---|---|
| 19 Nov | 33 passed, 1 skipped | P1 |
| 24 Nov | 48, 54, 55, then 69 passed, 1 skipped | P2, P3 |
| 26 Nov | 73, 74, then 107 / 111 passed, 1 skipped | P3, P4, P5 |
| 27 Nov | 122 passed | P5 |
| 2 Dec | 142, then 158 passed, 1 skipped | P6 sections 5 and 9.4 |
| 3 Dec | 171, then 179 passed | P6 sections 10 and 11 |
| 7 Dec | 203, then 224 | P6 sections 12 and 13 |
| 8 Dec | 249, then 264 (265 collected at `29dff29`) | P6 sections 14 and 15 |
| 10 Dec | 275 passed | commit `864703a` |

## B7. Bugs and hurdles fixed

| date | problem | cause | fix | source |
|---|---|---|---|---|
| 19 Nov | every LeRobot 0.7 training would stop at start | `--wandb.*` became `--trackio.*` | flag translated per LeRobot version | P1 |
| 19 Nov | a test failed in both envs | `duration_s` hard-coded 45 | the test reads the config | P1 |
| 24 Nov | arm went back into the emptied hole; step stalled | gripper rest value was read with the torque off (~12 instead of 2.6) | absolute gripper reference 2.6; never restart once the arm went out | P2 |
| 24 Nov | arm held 0.7 s, then jerked | with 10 flow steps the next chunk came about 70 ms before actions ran out | 5 flow steps | P2 |
| 24 Nov | started lifts sank back | RTC horizon 10: chunks did not follow the old plan | horizon 30 | P2 |
| 24 Nov | **my desk test connected the real arm without your yes** | `chat` ignored `runtime.mock: true` | config honoured + test; test scripts never answer "Ready?" | P3 |
| 24 Nov | VLM said "pill" for empty holes | 14 px holes, blurred crops | OpenCV decides empty/pill; VLM only colours | P3 |
| 26 Nov | "put the red pills in bin 2" asked "which one?" | plural not read as "all" | rule fixed | P3 |
| 26 Nov | false "I cannot see it in bin 2" | one picture, threshold | median of 8 pictures, `bin_px` logged | P3 |
| 26 Nov | **LLM chose a bin nobody said** | the LLM's bin filled the gap | a bin only from words or the last move | P3, commit `28ed414` |
| 26 Nov | LLM loaded on the VLA's GPU | Ollama's Vulkan backend ignores `CUDA_VISIBLE_DEVICES` | `OLLAMA_VULKAN=0`, pinned by UUID | P4 |
| 26 Nov | Ollama servers left running | early return before clean-up | servers always stopped, also after errors | P4 |
| 26 Nov | "I stopped." came 1.3 s late | the voice finished its current sentence first | safety sentences made at start-up | P4 |
| 26 Nov | VLA ×2.1 slower while the VLM looked | same GPU | no VLM while the arm moves | P4 |
| 26 Nov | agent ran without LangGraph in env gpu | old LangGraph refused a node named like a state key | nodes renamed `do_<step>` | P4 |
| 26 Nov | robot waited 2–18 s and shook at rest | recordings stand still a median 8.0 s before moving; the model learned it | trimmed dataset + retraining | P5 |
| 26 Nov | multi-GPU training on Windows impossible | no NCCL; gloo crashes on GPU tensors | one training per GPU; later WSL2 | P5 section 5 |
| 27 Nov | trim missed episodes 0 and 30 | the follower's start snap counted as motion | trim2 starts from the leader arm | P5 |
| 27 Nov | sentences cut off | 0.1 s of noise counted as barge-in | 0.3 s confirm + log + repeat | P5 |
| 27 Nov | "Start. Stop." did not stop | "stop" only as a whole sentence | stop anywhere in a sentence, no LLM | P5 |
| 27 Nov | "Act as a senior recruiter ..." was answered (prompt injection) | no topic rule | fixed-code answer + SCOPE rule | P5, commit `6b5adb8` |
| 27 Nov → 1 Dec | trim2 training stopped at step 5000 | WinError 1314: the `checkpoints/last` symlink needs admin rights | directory junction (`robot/tools/train_launcher.py`) | P5, commit `52ff7c7` |
| 2 Dec | 18 understanding bugs (counts, which pill, "don't", speed requests, own-voice filter, …) | see P6 table | each with a test | P6 section 1 |
| 2 Dec | diffusers install would downgrade `huggingface_hub` | dependency pin | `--no-deps` | P6 section 9.2 |
| 3 Dec | arm did not start after the first pick / turned back | models learned "pill in a bin = done" | policy sees empty bins until the release | P6 sections 10–11 |
| 3 Dec | a missed pill dropped the rest of the task | queue logic | retry, the others, one more try, summary | commit `b77571f` |
| 7 Dec | grasp beside the pill | trained with one pill on the table | only the target pill visible to the policy | P6 section 12 |
| 7 Dec | a plan took 10 s offline | Python GIL with a busy thread | `runtime.gil_switch_ms` | P6 section 12 |
| 7 Dec | arm froze after the grasp | ACT replanning every 25 actions | back to 50 | commit `48c8ad1` |
| 7 Dec | "just stuck" 25 s after a good pick | home pose check too strict | within 20° + still = home | commit `4724043` |
| 8 Dec | about 600 lines of regex in the planner did not generalise | rule-based understanding | reasoner over a world model + second reading | commit `37bb558` |
| 8 Dec | arm went into an emptied hole (glare read as a white pill) | "still there" check | only the same pill counts | P6 section 14 |
| 8 Dec | greeting before the camera settled | timing | wait for calm holes | commit `29dff29` |
| 10 Dec | empty holder read as full; shadows as yellow pills | camera moved about 10 px; dark warm colours | ECC self-alignment; yellow needs brightness ≥ 130; bigger minimum blob | commit `864703a` |
| 11 Dec | the 2 code-43 GPUs came back and the numbering changed | hardware | new GPU plan | commit `e9b5a95` |
| 11 Dec | round 1 crashed at the first checkpoint | WinError 1314 again (VLA study launcher) | junction launcher `scripts/vla_study/lerobot_train_win.py` | commit `d5584b1` |
| 11 Dec | `lerobot/xvla-base` became `lerobot\xvla-base` | Windows path handling | local model copy | VS section 6 |
| 11 Dec | GPU memory over 11 GB gave no error, only 10–50× slower steps | Windows driver pages to RAM | judge smoke tests by s/step | VS section 6 |
| 13 Dec | WSL move to D: failed halfway ("Access denied") | WSL `--manage --move` | registry BasePath set to the D: folder | this session (not in a repo file) |
| 13 Dec | GR00T: out of memory, 40 s/step, then 80 s/step | full model on every rank; 1.62B trainable; unsharded root; memory spill; bf16 emulation | CPU build, LoRA, `wrap_modules`, CPU offload + gloo, `use_bf16=false` | VS section 6b, commit `8ac14c3` |
| 13 Dec | pi0.5 CPU test on Windows crashed 3 times (segfault in `load_file`) | free Windows commit memory fell from 27.7 GB to 6.4 GB because the WSL VM running GR00T holds memory. The weights file itself is fine (SHA-256 matches Hugging Face) | not fixed; test after GR00T finishes | this session (not in a repo file) |

## B8. Status of the exposé items

| item | status | what exists | files |
|---|---|---|---|
| **RAG** | **Not done in the current system.** Done in the July prototype only. | July 2026: `PillKnowledgeBase` with sentence-transformers `all-MiniLM-L6-v2` + numpy cosine search over a small pill knowledge base, and a keyword fallback (HANDOFF.md, decision 4). **Not carried over** into v1/v2. The v2 code has no retrieval module. | old: `E:\Rahul\Application_Project_Rahul\Intuitive_Robot\modules\rag\pill_kb.py`, `data\knowledge_base\pills.json`; new: none |
| **Saliency explanations** | **Not done** | No saliency, Grad-CAM or attention maps anywhere in the repo. What exists instead: a text explanation (the reasoner's `why`, spoken and shown with the plan; the plan drawn on the camera picture). | `robot/brain/reasoner.py`, `robot/app/web/` (commit `73fdfed`) |
| **Uncertainty estimation** | **Partly, not calibrated** | (1) Vision: a pill colour can be "unsure" (white/grey) → the robot asks or the VLM checks. (2) Language: two independent readings of the request; disagreement → propose / ask. (3) The arm: stall detector and "pill in gripper" from joint values. None of these is a calibrated probability or conformal prediction. | `robot/senses/perception.py`, `robot/brain/reasoner.py`, `robot/body/arm_phases.py` |
| **Red teaming** | **Partly** | Fixed-code guards before the LLM: prompt injection ("act as", "ignore your instructions", "system prompt", "jailbreak", …), speed/safety changes, "repeat after me", bin → hole. 4 adversarial sentences are in the 62-sentence set (ids 39, 40, 51, 52), plus off-topic cases; all pass with 0 wrong moves. **No systematic red-teaming campaign** (no generated attacks, no attack success rate). | `robot/brain/planner.py` lines 148–195, `data/eval_sentences.json`, `tests/test_desk_test_27nov.py`, `tests/test_robot_test_2dec.py` |

**Design decisions behind these items**
- **Two independent readings of a request** (8 Dec), instead of one LLM judging its own plan.
  - Why (measured, P6 section 14): asked to judge, the 7B model rejected right plans and passed
    wrong ones. Asked to solve the request itself, it was more reliable. 42 held-out sentences:
    judge style 29 right, 2 wrong moves; two readings 32 right, 2 wrong moves (qwen2.5:7b).
  - PROOF [Wang et al., 2022], Abstract: "Self-consistency leverages the intuition that a complex
    reasoning problem typically admits multiple different ways of thinking leading to its unique
    correct answer." https://arxiv.org/abs/2203.11171
  - Honest: our method is 2 readings with different prompts compared in code, not sampling many
    paths and taking a majority vote. The paper supports the idea, not our exact method.
- **Ask when unsure.**
  - PROOF [Ren et al., 2023, KnowNo], Abstract: a framework "for measuring and aligning the
    uncertainty of LLM-based planners such that they know when they don't know and ask for help
    when needed." https://arxiv.org/abs/2307.01928
  - Honest: KnowNo "builds on the theory of conformal prediction to provide statistical
    guarantees" (same abstract). **We have no such guarantee.** Our "ask" comes from rules and
    disagreement.
- **Injection and safety guards in fixed code, not in the prompt.**
  - Why: on 27 Nov the LLM followed "Act as a senior recruiter" (P5).
  - PROOF [Greshake et al., 2023], Abstract: "Prompt Injection (PI) attacks enable attackers to
    override original instructions and employed controls." https://arxiv.org/abs/2302.12173
- **Hand-written adversarial test sentences.**
  - PROOF [Perez et al., 2022], Abstract: "Prior work identifies harmful behaviors before deployment
    by using human annotators to hand-write test cases. However, human annotation is expensive,
    limiting the number and diversity of test cases." https://arxiv.org/abs/2202.03286
  - Honest: this paper shows that hand-written tests, which is what we have, are limited. A real
    red-teaming step would generate many more attacks.
- **Proposed next step for the grasp: a data flywheel / DAgger-style corrections** (P6 section 14,
  not started).
  - PROOF [Ross et al., 2011], Abstract: "Sequential prediction problems such as imitation learning,
    where future observations depend on previous predictions (actions), violate the common i.i.d.
    assumptions made in statistical learning." https://arxiv.org/abs/1011.0686

---

## Papers opened for these notes (13 Dec 2026)

| short name | paper | link | what I read |
|---|---|---|---|
| Zhao et al., 2023 | Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT) | https://arxiv.org/abs/2304.13705 | abstract + full HTML text |
| Chi et al., 2023 | Diffusion Policy: Visuomotor Policy Learning via Action Diffusion | https://arxiv.org/abs/2303.04137 | abstract + full HTML text |
| Song et al., 2020 | Denoising Diffusion Implicit Models | https://arxiv.org/abs/2010.02502 | abstract |
| Black et al., 2025 | Real-Time Execution of Action Chunking Flow Policies | https://arxiv.org/abs/2506.07339 | abstract |
| Shukor et al., 2025 | SmolVLA | https://arxiv.org/abs/2506.01844 | abstract |
| Physical Intelligence, 2025 | π0.5: a Vision-Language-Action Model with Open-World Generalization | https://arxiv.org/abs/2504.16054 | abstract |
| Zhao et al., 2023 (FSDP) | PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel | https://arxiv.org/abs/2304.11277 | abstract |
| Hu et al., 2021 | LoRA: Low-Rank Adaptation of Large Language Models | https://arxiv.org/abs/2106.09685 | abstract |
| Ren et al., 2021 | ZeRO-Offload: Democratizing Billion-Scale Model Training | https://arxiv.org/abs/2101.06840 | abstract |
| Chen et al., 2016 | Training Deep Nets with Sublinear Memory Cost | https://arxiv.org/abs/1604.06174 | abstract |
| Micikevicius et al., 2017 | Mixed Precision Training | https://arxiv.org/abs/1710.03740 | abstract |
| Wang et al., 2022 | Self-Consistency Improves Chain of Thought Reasoning in Language Models | https://arxiv.org/abs/2203.11171 | abstract |
| Ren et al., 2023 | Robots That Ask For Help (KnowNo) | https://arxiv.org/abs/2307.01928 | abstract |
| Greshake et al., 2023 | Not what you've signed up for: ... Indirect Prompt Injection | https://arxiv.org/abs/2302.12173 | abstract |
| Perez et al., 2022 | Red Teaming Language Models with Language Models | https://arxiv.org/abs/2202.03286 | abstract |
| Ross et al., 2011 | A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger) | https://arxiv.org/abs/1011.0686 | abstract |

Not opened (so no quote): ECC image alignment (Evangelidis & Psarakis 2008), any skin-colour
detection paper, and the Kokoro voice model.
